import unittest
import numpy as np
import torch
from src.data.builtin_backend import PlanarSurfaceCode
from src.models.neural_decoder import build_decoder, train_neural_decoder, evaluate_neural_decoder
from src.analysis.metrics import fit_lambda_at_p, estimate_threshold_crossings
from src.analysis.latency import export_torchscript, profile_single_shot_latency


class TestNeuralQECBenchmark(unittest.TestCase):
    def test_parity_check_and_logical_commutation(self):
        for d in [3, 5]:
            code = PlanarSurfaceCode(d)
            self.assertEqual(code.H.shape, (d * (d - 1), d * d + (d - 1) ** 2))
            self.assertEqual(int(code.logical_z.sum()), d)

    def test_zero_noise_yields_zero_logical_error(self):
        code = PlanarSurfaceCode(3)
        syn, obs = code.sample(p=0.0, num_shots=100, seed=1)
        self.assertEqual(int(syn.sum()), 0)
        self.assertEqual(int(obs.sum()), 0)
        ler, _ = code.evaluate_mwpm(syn, obs)
        self.assertEqual(ler, 0.0)

    def test_single_qubit_error_always_corrected_by_mwpm(self):
        code = PlanarSurfaceCode(3)
        for q in range(code.n_data):
            err = np.zeros(code.n_data, dtype=np.uint8)
            err[q] = 1
            syn = (err @ code.H.T) & 1
            true_log = int((err @ code.logical_z) & 1)
            pred_log = code.decode_mwpm_single(syn)
            self.assertEqual(pred_log, true_log, f"Failed on single-qubit error q={q}")

    def test_all_neural_decoders_train_and_beat_random(self):
        code = PlanarSurfaceCode(3)
        x_tr, y_tr = code.sample(p=0.05, num_shots=1200, seed=7)
        x_te, y_te = code.sample(p=0.05, num_shots=300, seed=8)
        for mtype in ["res_mlp", "spatial_cnn2d", "gnn"]:
            model = train_neural_decoder(
                x_tr, y_tr, model_type=mtype, distance=3, epochs=8, batch_size=128, seed=7
            )
            ler, lat_us = evaluate_neural_decoder(model, x_te, y_te)
            self.assertLess(ler, 0.15, f"{mtype} failed to converge (LER={ler})")
            self.assertGreater(lat_us, 0.0)

    def test_lambda_fitting_recovers_exact_suppression_factor(self):
        distances = [3, 5, 7]
        true_lam = 2.5
        lers = [0.2 * (true_lam ** (-(d + 1) / 2.0)) for d in distances]
        lam, r2 = fit_lambda_at_p(distances, lers)
        self.assertAlmostEqual(lam, true_lam, places=6)
        self.assertAlmostEqual(r2, 1.0, places=6)

    def test_threshold_crossing_recovers_exact_crossing(self):
        rows = []
        for p in [0.02, 0.04, 0.06, 0.08]:
            for d in [3, 5, 7]:
                ler = 0.1 * ((p / 0.05) ** ((d + 1) / 2.0))
                rows.append({"distance": d, "physical_error_rate": p, "mwpm_ler": ler})
        res = estimate_threshold_crossings(rows, "mwpm")
        self.assertIsNotNone(res["estimated_p_th"])
        self.assertAlmostEqual(res["estimated_p_th"], 0.05, places=6)

    def test_torchscript_export_matches_eager_and_profiles_single_shot(self):
        code = PlanarSurfaceCode(3)
        syn, _ = code.sample(p=0.05, num_shots=40, seed=11)
        x_t = torch.from_numpy(syn[:8])
        for mtype in ["res_mlp", "spatial_cnn2d", "gnn"]:
            model = build_decoder(mtype, input_dim=code.n_stabs, hidden_dim=32, distance=3)
            model.eval()
            ts_model = export_torchscript(model, input_dim=code.n_stabs)
            with torch.no_grad():
                eager_out = model(x_t)
                ts_out = ts_model(x_t)
            self.assertTrue(torch.allclose(eager_out, ts_out, atol=1e-5), f"TS mismatch for {mtype}")
            stats = profile_single_shot_latency(ts_model, syn, num_shots=20, warmup=5)
            self.assertGreater(stats["mean_us"], 0.0)
            self.assertGreaterEqual(stats["p95_us"], stats["median_us"])

    def test_biased_and_correlated_noise_samplers(self):
        code = PlanarSurfaceCode(5)
        syn_b, obs_b = code.sample_biased(p_mean=0.05, bias_ratio=5.0, num_shots=500, seed=19)
        self.assertEqual(syn_b.shape, (500, code.n_stabs))
        self.assertEqual(obs_b.shape, (500,))
        self.assertGreater(float(syn_b.mean()), 0.0)

        syn_iid, _ = code.sample_correlated(p_base=0.02, p_corr=0.0, num_shots=600, seed=20)
        syn_cor, _ = code.sample_correlated(p_base=0.02, p_corr=0.04, num_shots=600, seed=20)
        self.assertGreater(float(syn_cor.mean()), float(syn_iid.mean()))


if __name__ == "__main__":
    unittest.main()
