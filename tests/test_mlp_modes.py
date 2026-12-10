import torch
import torch.nn.functional as F
from elbalor import ArchD_MLP, project_gradients_orthogonal


def test_fixed_mode_backward_compatible():
    model = ArchD_MLP(input_dim=64, hidden_dims=(32, 32),
                      output_dim=10, num_tasks=3)   # fixed default
    x = torch.randn(4, 64)
    for t in range(3):
        assert model(x, t).shape == (4, 10)
    # get_task_parameters returns task-specific biases
    params = model.get_task_parameters(1)
    assert any(p is model.fc1.task_biases[1] for p in params)


def test_emergent_mode_no_task_idx():
    model = ArchD_MLP(input_dim=64, hidden_dims=(32, 32),
                      output_dim=10, num_tasks=None,
                      task_bias_mode="emergent")
    x = torch.randn(4, 64)
    out = model(x)                # no task_idx
    assert out.shape == (4, 10)
    assert len(model.heads) == 1  # single shared head


def test_none_mode_no_task_bias():
    model = ArchD_MLP(input_dim=64, hidden_dims=(32, 32),
                      output_dim=10, num_tasks=None,
                      task_bias_mode="none")
    assert model.fc1.task_biases is None
    assert model.fc1.task_bias is None
    out = model(torch.randn(4, 64))
    assert out.shape == (4, 10)


def test_inference_learning_through_wrapper():
    torch.manual_seed(0)
    model = ArchD_MLP(input_dim=64, hidden_dims=(32, 32),
                      output_dim=10, num_tasks=None,
                      task_bias_mode="emergent",
                      inference_learning=True)
    model.eval()

    W0 = model.fc1.weight.clone()
    C0 = model.fc1.C_real.clone()

    x = torch.randn(8, 64)
    for _ in range(10):
        model(x)
        model.apply_therma_updates()

    assert torch.allclose(model.fc1.weight, W0), "base moved at inference"
    assert (model.fc1.C_real - C0).abs().sum() > 0, "memory did not grow"


def test_toggle_inference_learning():
    model = ArchD_MLP(input_dim=64, hidden_dims=(32, 32),
                      output_dim=10, num_tasks=None,
                      task_bias_mode="emergent",
                      inference_learning=False)
    assert model.fc1.inference_learning is False
    model.set_inference_learning(True)
    assert model.fc1.inference_learning is True
    assert model.fc2.inference_learning is True


def test_build_graph_returns_two_graphs():
    torch.manual_seed(0)
    model = ArchD_MLP(input_dim=64, hidden_dims=(32, 32),
                      output_dim=10, num_tasks=2)
    model.train()
    for _ in range(20):
        out = model(torch.randn(8, 64), 0)
        F.mse_loss(out, torch.zeros_like(out)).backward()
        model.apply_therma_updates()

    graphs = model.build_graph(threshold=1e-4)
    assert set(graphs.keys()) == {"fc1", "fc2"}
    assert graphs["fc1"].summary()["num_edges"] >= 0


if __name__ == "__main__":
    import sys, traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed, failed = 0, []
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}"); passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed.append((t.__name__, traceback.format_exc()))
    print(f"\n{passed}/{len(tests)} passed")
    if failed:
        for name, tb in failed:
            print("\n" + "=" * 60); print(name); print("=" * 60); print(tb)
        sys.exit(1)