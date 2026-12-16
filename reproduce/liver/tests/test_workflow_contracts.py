"""Small deterministic tests for the selected liver reproduction contracts."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import pandas as pd

LIVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIVER / "workflows"))
sys.path.insert(0, str(LIVER / "analysis"))
import common
import run_stage2
import pathway_databases
import target_sets
import target_adapter


class InputIdentityTests(unittest.TestCase):
    def test_adapter_standalone_entry_cannot_start_training(self):
        with mock.patch.object(target_adapter, "load_frozen_training") as loader:
            with self.assertRaisesRegex(SystemExit, r"workflows/train\.py.*--run"):
                target_adapter.main()
            loader.assert_not_called()

    def test_changed_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"input.csv"
            path.write_text("original")
            expected = common.record(path)
            path.write_text("modified")
            with self.assertRaises(ValueError):
                common.verify(path, expected)

    def test_registry_cannot_escape_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); registry=root/"registry.json"
            registry.write_text(json.dumps([dict(path="../other",bytes=1,sha256="a"*64)]))
            with self.assertRaises(ValueError):
                common.verify_registry(root,registry)

    def test_existing_output_is_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                common.require_new_output(Path(tmp))


class Stage2ContractTests(unittest.TestCase):
    def test_selected_gap_and_seeds_are_explicit(self):
        args=types.SimpleNamespace(input=Path("input"),skeletons=Path("skeletons"),
                                   output=Path("new_run"),cell_type="Hep.PV",compute="cuda")
        command=run_stage2.command(args,Path("handoff"))
        self.assertEqual(command[command.index("--max_phase_gap")+1],str(np.pi/2))
        self.assertEqual(command[command.index("--seed")+1],"2026")
        self.assertEqual(command[command.index("--epochs")+1],"500")
        self.assertEqual(command[command.index("--only_cell_type")+1],"Hep.PV")

    def test_support_gate_rejects_collapsed_phase(self):
        with self.assertRaises(ValueError):
            run_stage2.check_forward_support(np.zeros(20))

    def test_support_gate_accepts_full_cycle(self):
        self.assertEqual(run_stage2.check_forward_support(np.linspace(0,2*np.pi,96,endpoint=False))["sources_without_destination"],0)


class EnrichmentTests(unittest.TestCase):
    def test_manuscript_mode_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"edges.csv"
            pd.DataFrame(dict(cell_type=["Hep.PV"]*4,tf=["TF"]*4,target=list("abcd"),
                              abs_peak_zt_h=[0,11.75,12,23.75],retention_fraction_0p5pct=[.1]*4,
                              retention_fraction_1pct=[.2]*4,retention_fraction_2pct=[.3]*4)).to_csv(path,index=False)
            self.assertEqual(target_sets.prepare_edges(path)["mode"].tolist(),
                             ["Light dominant","Light dominant","Dark dominant","Dark dominant"])

    def test_ora_background_and_queries(self):
        genes={f"g{i}" for i in range(20)}
        backgrounds={ct:{"target":genes,"endpoint":genes|{"TF"}} for ct in target_sets.CELL_TYPES}
        databases={db:{"term":("Term",{f"g{i}" for i in range(10)})} for db in target_sets.DATABASE_ORDER}
        rows=[]
        for ct in target_sets.CELL_TYPES:
            for mode in target_sets.MODES:
                for i in range(5):
                    rows.append(dict(cell_type=ct,mode=mode,tf="TF",target=f"g{i}",
                                     retention_fraction_0p5pct=1,retention_fraction_1pct=1,retention_fraction_2pct=1))
        table,queries,coverage,membership=target_sets.run_ora(pd.DataFrame(rows),backgrounds,databases,pathway_databases)
        self.assertEqual(len(queries),240)
        self.assertTrue((table.term_size==10).all())
        self.assertTrue((table.query_scoreable_genes==5).all())
        self.assertFalse(membership.duplicated(["cell_type","scope","sparsity","mode","gene"]).any())
        self.assertTrue((table.q_query==table.p_value).all())

    def test_bh_uses_all_zero_overlap_tests(self):
        np.testing.assert_allclose(pathway_databases.bh(np.array([.01,.2,1.])),[.03,.3,1.])


if __name__ == "__main__":
    unittest.main()
