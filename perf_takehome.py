"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

from collections import defaultdict
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        # Simple slot packing that just uses one slot per instruction bundle
        instrs = []
        for engine, slot in slots:
            instrs.append({engine: [slot]})
        return instrs

    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def add_packed(self, instr_dict):
        """Add a packed VLIW instruction with multiple slots in one cycle"""
        self.instrs.append(instr_dict)

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def scratch_const_noload(self, val, name=None):
        """Allocate constant without emitting load - for deferred loading"""
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.const_map[val] = addr
        return self.const_map[val]

    def build_hash(self, val_hash_addr, tmp1, tmp2, round, i):
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            slots.append(("alu", (op1, tmp1, val_hash_addr, self.scratch_const(val1))))
            slots.append(("alu", (op3, tmp2, val_hash_addr, self.scratch_const(val3))))
            slots.append(("alu", (op2, val_hash_addr, tmp1, tmp2)))
            slots.append(("debug", ("compare", val_hash_addr, (round, i, "hash_stage", hi))))

        return slots

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        Highly optimized kernel using SIMD vectorization and VLIW packing.

        Key optimizations:
        1. Process 2*VLEN (16) elements per iteration using two pipelines (A and B)
        2. Interleave operations to maximize slot utilization
        3. Use loops with jumps instead of full unrolling
        4. Pack independent operations into single cycles
        5. Amortize loop overhead over more elements
        """
        # Process 2 VLEN vectors per iteration for better throughput
        STRIDE = 2 * VLEN  # 16 elements per iteration

        # Pre-allocate all constants
        hash_consts = []
        for (op1, val1, op2, op3, val3) in HASH_STAGES:
            hash_consts.append((self.scratch_const_noload(val1), self.scratch_const_noload(val3)))

        zero_const = self.scratch_const_noload(0)
        one_const = self.scratch_const_noload(1)
        vlen_const = self.scratch_const_noload(VLEN)
        stride_const = self.scratch_const_noload(STRIDE)

        # Scalar scratch for parameters
        init_vars = [
            "rounds", "n_nodes", "batch_size", "forest_height",
            "forest_values_p", "inp_indices_p", "inp_values_p",
        ]
        for v in init_vars:
            self.alloc_scratch(v, 1)

        # Dual pipeline vectors - A and B
        v_idx_a = self.alloc_scratch("v_idx_a", VLEN)
        v_idx_b = self.alloc_scratch("v_idx_b", VLEN)
        v_val_a = self.alloc_scratch("v_val_a", VLEN)
        v_val_b = self.alloc_scratch("v_val_b", VLEN)
        v_node_a = self.alloc_scratch("v_node_a", VLEN)
        v_node_b = self.alloc_scratch("v_node_b", VLEN)
        v_tmp1_a = self.alloc_scratch("v_tmp1_a", VLEN)
        v_tmp1_b = self.alloc_scratch("v_tmp1_b", VLEN)
        v_tmp2_a = self.alloc_scratch("v_tmp2_a", VLEN)
        v_tmp2_b = self.alloc_scratch("v_tmp2_b", VLEN)
        v_addr_a = self.alloc_scratch("v_addr_a", VLEN)
        v_addr_b = self.alloc_scratch("v_addr_b", VLEN)

        # Broadcast vectors for constants
        v_zero = self.alloc_scratch("v_zero", VLEN)
        v_one = self.alloc_scratch("v_one", VLEN)
        v_n_nodes = self.alloc_scratch("v_n_nodes", VLEN)
        v_fvp = self.alloc_scratch("v_fvp", VLEN)

        # Hash constant vectors
        v_hash_consts = []
        for hi in range(len(HASH_STAGES)):
            v_hash_consts.append((
                self.alloc_scratch(f"v_hash{hi}_c1", VLEN),
                self.alloc_scratch(f"v_hash{hi}_c2", VLEN)
            ))

        # Loop counters and pointers
        loop_i = self.alloc_scratch("loop_i")
        loop_round = self.alloc_scratch("loop_round")
        loop_cond = self.alloc_scratch("loop_cond")
        tmp_scalar = self.alloc_scratch("tmp_scalar")
        idx_ptr_a = self.alloc_scratch("idx_ptr_a")
        idx_ptr_b = self.alloc_scratch("idx_ptr_b")
        val_ptr_a = self.alloc_scratch("val_ptr_a")
        val_ptr_b = self.alloc_scratch("val_ptr_b")

        # Load parameters efficiently
        self.add_packed({"load": [("const", tmp_scalar, 0), ("const", loop_i, 1)]})
        self.add_packed({"load": [("load", self.scratch["rounds"], tmp_scalar), ("load", self.scratch["n_nodes"], loop_i)]})
        self.add_packed({"load": [("const", tmp_scalar, 2), ("const", loop_i, 3)]})
        self.add_packed({"load": [("load", self.scratch["batch_size"], tmp_scalar), ("load", self.scratch["forest_height"], loop_i)]})
        self.add_packed({"load": [("const", tmp_scalar, 4), ("const", loop_i, 5)]})
        self.add_packed({"load": [("load", self.scratch["forest_values_p"], tmp_scalar), ("load", self.scratch["inp_indices_p"], loop_i)]})
        self.add_packed({"load": [("const", tmp_scalar, 6)]})
        self.add_packed({"load": [("load", self.scratch["inp_values_p"], tmp_scalar)]})

        # Load constants
        self.add_packed({"load": [("const", zero_const, 0), ("const", one_const, 1)]})
        self.add_packed({"load": [("const", vlen_const, VLEN), ("const", stride_const, STRIDE)]})

        # Load hash constants
        for hi in range(len(HASH_STAGES)):
            c1_addr, c2_addr = hash_consts[hi]
            (op1, val1, op2, op3, val3) = HASH_STAGES[hi]
            self.add_packed({"load": [("const", c1_addr, val1), ("const", c2_addr, val3)]})

        # Broadcast constants to vectors
        self.add_packed({"valu": [
            ("vbroadcast", v_zero, zero_const),
            ("vbroadcast", v_one, one_const),
            ("vbroadcast", v_n_nodes, self.scratch["n_nodes"]),
            ("vbroadcast", v_fvp, self.scratch["forest_values_p"]),
        ]})

        # Broadcast hash constants
        for hi in range(0, len(HASH_STAGES), 3):
            valu_ops = []
            for hj in range(hi, min(hi + 3, len(HASH_STAGES))):
                c1_addr, c2_addr = hash_consts[hj]
                vc1, vc2 = v_hash_consts[hj]
                valu_ops.append(("vbroadcast", vc1, c1_addr))
                valu_ops.append(("vbroadcast", vc2, c2_addr))
            self.add_packed({"valu": valu_ops})

        self.add("flow", ("pause",))

        # Initialize round loop
        self.add_packed({"load": [("const", loop_round, 0)]})

        round_loop_start = len(self.instrs)

        # Initialize batch loop and pointers
        self.add_packed({
            "load": [("const", loop_i, 0)],
            "alu": [
                ("+", idx_ptr_a, self.scratch["inp_indices_p"], zero_const),
                ("+", val_ptr_a, self.scratch["inp_values_p"], zero_const),
            ],
        })
        self.add_packed({
            "alu": [
                ("+", idx_ptr_b, idx_ptr_a, vlen_const),
                ("+", val_ptr_b, val_ptr_a, vlen_const),
            ],
        })

        batch_loop_start = len(self.instrs)

        # CYCLE 1-2: Load all indices and values
        self.add_packed({"load": [("vload", v_idx_a, idx_ptr_a), ("vload", v_idx_b, idx_ptr_b)]})
        self.add_packed({"load": [("vload", v_val_a, val_ptr_a), ("vload", v_val_b, val_ptr_b)]})

        # CYCLE 3: Compute addresses for both pipelines
        self.add_packed({"valu": [("+", v_addr_a, v_idx_a, v_fvp), ("+", v_addr_b, v_idx_b, v_fvp)]})

        # CYCLES 4-11: Load node values (scatter-gather, 2 per cycle, interleaved)
        self.add_packed({"load": [("load", v_node_a + 0, v_addr_a + 0), ("load", v_node_a + 1, v_addr_a + 1)]})
        self.add_packed({"load": [("load", v_node_b + 0, v_addr_b + 0), ("load", v_node_b + 1, v_addr_b + 1)]})
        self.add_packed({"load": [("load", v_node_a + 2, v_addr_a + 2), ("load", v_node_a + 3, v_addr_a + 3)]})
        self.add_packed({"load": [("load", v_node_b + 2, v_addr_b + 2), ("load", v_node_b + 3, v_addr_b + 3)]})
        self.add_packed({"load": [("load", v_node_a + 4, v_addr_a + 4), ("load", v_node_a + 5, v_addr_a + 5)]})
        self.add_packed({"load": [("load", v_node_b + 4, v_addr_b + 4), ("load", v_node_b + 5, v_addr_b + 5)]})
        self.add_packed({"load": [("load", v_node_a + 6, v_addr_a + 6), ("load", v_node_a + 7, v_addr_a + 7)]})
        self.add_packed({"load": [("load", v_node_b + 6, v_addr_b + 6), ("load", v_node_b + 7, v_addr_b + 7)]})

        # XOR val with node_val for both pipelines
        self.add_packed({"valu": [("^", v_val_a, v_val_a, v_node_a), ("^", v_val_b, v_val_b, v_node_b)]})

        # Hash computation - dual pipeline, using valu limit of 6
        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            vc1, vc2 = v_hash_consts[hi]
            # First cycle: compute tmp1 and tmp2 for both A and B
            self.add_packed({"valu": [
                (op1, v_tmp1_a, v_val_a, vc1), (op3, v_tmp2_a, v_val_a, vc2),
                (op1, v_tmp1_b, v_val_b, vc1), (op3, v_tmp2_b, v_val_b, vc2),
            ]})
            # Second cycle: combine for both A and B
            self.add_packed({"valu": [
                (op2, v_val_a, v_tmp1_a, v_tmp2_a),
                (op2, v_val_b, v_tmp1_b, v_tmp2_b),
            ]})

        # idx computation for both pipelines
        # tmp1 = val & 1, idx = idx + idx (double)
        self.add_packed({"valu": [
            ("&", v_tmp1_a, v_val_a, v_one), ("+", v_idx_a, v_idx_a, v_idx_a),
            ("&", v_tmp1_b, v_val_b, v_one), ("+", v_idx_b, v_idx_b, v_idx_b),
        ]})
        # tmp1 = 1 + tmp1
        self.add_packed({"valu": [
            ("+", v_tmp1_a, v_tmp1_a, v_one),
            ("+", v_tmp1_b, v_tmp1_b, v_one),
        ]})
        # idx = idx + tmp1
        self.add_packed({"valu": [
            ("+", v_idx_a, v_idx_a, v_tmp1_a),
            ("+", v_idx_b, v_idx_b, v_tmp1_b),
        ]})
        # tmp1 = idx < n_nodes
        self.add_packed({"valu": [
            ("<", v_tmp1_a, v_idx_a, v_n_nodes),
            ("<", v_tmp1_b, v_idx_b, v_n_nodes),
        ]})

        # vselect (only 1 flow op per cycle)
        self.add_packed({"flow": [("vselect", v_idx_a, v_tmp1_a, v_idx_a, v_zero)]})
        self.add_packed({"flow": [("vselect", v_idx_b, v_tmp1_b, v_idx_b, v_zero)]})

        # Store results (2 stores per cycle limit)
        self.add_packed({"store": [("vstore", idx_ptr_a, v_idx_a), ("vstore", val_ptr_a, v_val_a)]})
        self.add_packed({"store": [("vstore", idx_ptr_b, v_idx_b), ("vstore", val_ptr_b, v_val_b)]})

        # Update pointers and loop counter
        self.add_packed({"alu": [
            ("+", idx_ptr_a, idx_ptr_a, stride_const),
            ("+", idx_ptr_b, idx_ptr_b, stride_const),
            ("+", val_ptr_a, val_ptr_a, stride_const),
            ("+", val_ptr_b, val_ptr_b, stride_const),
            ("+", loop_i, loop_i, stride_const),
        ]})

        # Check loop condition
        self.add_packed({"alu": [("<", loop_cond, loop_i, self.scratch["batch_size"])]})

        # Jump back if more batches
        self.add_packed({"flow": [("cond_jump", loop_cond, batch_loop_start)]})

        # Increment round and check
        self.add_packed({"alu": [("+", loop_round, loop_round, one_const)]})
        self.add_packed({"alu": [("<", loop_cond, loop_round, self.scratch["rounds"])]})

        # Jump back if more rounds
        self.add_packed({"flow": [("cond_jump", loop_cond, round_loop_start)]})

        # Final pause
        self.instrs.append({"flow": [("pause",)]})

BASELINE = 147734

def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)
    # print(kb.instrs)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])
        # Updating these in memory isn't required, but you can enable this check for debugging
        # assert machine.mem[inp_indices_p:inp_indices_p+len(inp.indices)] == ref_mem[inp_indices_p:inp_indices_p+len(inp.indices)]

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()
