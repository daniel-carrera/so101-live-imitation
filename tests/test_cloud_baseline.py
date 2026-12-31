#!/usr/bin/env python3
"""The cloud baseline's pieces, on the CPU with a tiny network: the ResNet policy, the messages, and the round trip
Mac -> learner -> Mac on localhost. Uses no GPU, no rig and no recorded sessions."""
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from live_imitation.buffer import CachedPatchBuffer, EpisodeData, extract_human_chunks
from live_imitation.cloud import wire
from live_imitation.cloud.client import CloudTrainer, Link, cloud_address
from live_imitation.cloud.learner import CloudLearner, FrameBuffer, serve
from live_imitation.cloud.netsim import NetSim
from live_imitation.model import LivePolicy
from live_imitation.resnet_policy import ARCHS, ResNetEncoder, ResNetPolicy, colour_jitter

torch.set_num_threads(2)
CPU = torch.device("cpu")
TOKEN = "test-token-not-a-secret"


def episode(eid: int, ticks: int = 40, seed: int = 0, outcome: int = 1) -> EpisodeData:
    rng = np.random.default_rng(seed + eid)
    human = np.zeros(ticks, np.uint8)
    human[5:25] = 1
    states = rng.normal(0, 20, (ticks, 6)).astype(np.float32)
    return EpisodeData(episode_id=eid, images=rng.integers(0, 255, (ticks, 2, 140, 140, 3), dtype=np.uint8), states=states,
                       actions=states + rng.normal(0, 1, (ticks, 6)).astype(np.float32), human=human, outcome_y=outcome,
                       timestamps=np.arange(ticks) / 20.0)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait(cond, seconds: float, what: str) -> None:
    t0 = time.perf_counter()
    while not cond():
        assert time.perf_counter() - t0 < seconds, f"timed out waiting for {what}"
        time.sleep(0.01)


def test_network() -> None:
    enc = ResNetEncoder(**ARCHS["resnet34"])
    blocks = [b for b in enc.blocks]
    assert len(blocks) == 16 and [b.c1.out_channels for b in blocks] == [64] * 3 + [128] * 4 + [256] * 6 + [512] * 3
    assert enc.stem.in_channels == 6 and enc.stem.kernel_size == (7, 7) and enc.stem.bias is None
    assert all(m.num_groups == 4 for m in enc.modules() if isinstance(m, torch.nn.GroupNorm))
    assert enc.proj[0].in_features == 512 * 4 * 4, "128 px in -> a 4x4 map of 512, flattened (no average pool)"
    n = sum(p.numel() for p in ResNetPolicy("resnet34").parameters())
    assert 30e6 < n < 35e6, n
    print(f"ok  ResNet-34 layout as in the paper's code: 16 blocks, 6 input channels, 4 groups, flatten; {n / 1e6:.1f} M weights in all")

    pol = ResNetPolicy("tiny")
    frames = torch.randint(0, 255, (3, 2, 140, 140, 3), dtype=torch.uint8)
    z = pol.spatial_head(frames)
    assert z.shape == (3, 512) and z.abs().max() <= 1.0
    pol.eval()
    assert torch.equal(pol.spatial_head(frames), pol.spatial_head(frames)), "no colour jitter outside training"
    pol.train()
    assert not torch.equal(pol.spatial_head(frames), pol.spatial_head(frames)), "colour jitter while training"
    print("ok  frames (b, 2, 140, 140, 3) -> 512 numbers; colour jitter only while training")

    x = torch.rand(5, 3, 16, 16)
    assert torch.allclose(colour_jitter(x, 0, 0, 0, 0), x, atol=1e-5), "zero strengths leave the picture alone"
    y = colour_jitter(x, 0.2, 0.2, 0.2, 0.02)
    assert y.min() >= 0 and y.max() <= 1 and 0.001 < (y - x).abs().mean() < 0.2
    print("ok  colour jitter: nothing at zero strength, small changes at the paper's strengths, stays in range")

    # The planner, the curve output and the loss are LivePolicy's own: same parts, same names.
    ours, theirs = LivePolicy(), ResNetPolicy("tiny")
    strip = lambda sd: {k: v.shape for k, v in sd.items() if not k.startswith("spatial_head.")}
    assert strip(ours.state_dict()) == strip(theirs.state_dict())
    states = np.random.default_rng(0).normal(0, 20, (50, 6)).astype(np.float32)
    theirs.lock_normalization(states, states)
    loss = theirs.ddpm_loss(frames, torch.zeros(3, 6), torch.zeros(3, 5, 6), torch.ones(3, 5))
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None for p in theirs.spatial_head.parameters())
    theirs.eval()
    chunks = theirs.predict_chunks(frames[:1], torch.zeros(1, 6))
    assert chunks.shape == (8, 5, 6) and torch.isfinite(chunks).all()
    print("ok  everything after vision is unchanged; a loss reaches every vision weight; a plan is 8 x 5 x 6")


def test_messages() -> None:
    a, b = socket.socketpair()
    arrays = {"u8": np.arange(600_000, dtype=np.uint8).reshape(2, 300_000), "f16": np.linspace(-1, 1, 7, dtype=np.float16),
              "empty": np.zeros((0, 6), np.float32), "flag": np.array(True)}
    out: dict = {}
    reader = threading.Thread(target=lambda: out.update(zip(("head", "arrays", "n"), wire.recv(b))))
    reader.start()
    sent = wire.send(a, {"op": "x", "n": 3}, arrays, compress=("u8",))
    reader.join(5)
    assert out["head"] == {"op": "x", "n": 3} and out["n"] == sent
    for k, v in arrays.items():
        assert out["arrays"][k].dtype == v.dtype and out["arrays"][k].shape == v.shape and np.array_equal(out["arrays"][k], v), k
    try:
        wire.send(a, {}, {"bad": np.array([object()])})
        raise AssertionError("an object array was sent")
    except wire.WireError:
        pass
    a.sendall(b"GET / HTTP/1.1\r\n\r\n")
    try:
        wire.recv(b)
        raise AssertionError("garbage was accepted")
    except wire.WireError:
        pass
    a.close(); b.close()
    assert cloud_address("10.0.0.5:9000") == ("10.0.0.5", 9000) and cloud_address(":8299") == ("127.0.0.1", 8299)
    print("ok  messages: arrays arrive bit for bit (with and without compression); object arrays and garbage are refused")


def test_frame_buffer_matches_the_local_buffer() -> None:
    """The cloud learner cuts chunks and masks exactly as the Mac's buffer does."""
    ep = episode(1)
    fb = FrameBuffer(200, CPU)
    learn = ep.human
    assert fb.add(ep.states, ep.actions, learn, ep.images[learn.astype(bool)]) == 20
    idx, q, c, m = extract_human_chunks(ep.states, ep.actions, learn)
    assert np.array_equal(fb.states[:20].numpy(), q) and np.array_equal(fb.chunks[:20].numpy(), c) and np.array_equal(fb.masks[:20].numpy(), m)
    assert np.array_equal(fb.frames[:20].numpy(), ep.images[idx])
    assert m[-1].tolist() == [1, 0, 0, 0, 0], "the last learn tick has one valid slot"
    small = FrameBuffer(8, CPU)
    small.add(ep.states, ep.actions, learn, ep.images[learn.astype(bool)])
    assert small.size == 8 and np.array_equal(small.states.numpy(), q[-8:]), "over capacity: the newest frames are kept"
    try:
        fb.add(ep.states, ep.actions, learn, ep.images[:3])
        raise AssertionError("a wrong frame count was accepted")
    except ValueError:
        pass
    print("ok  the learner's buffer holds the same frames, joints, chunks and masks as extract_human_chunks gives")


def test_round_trip() -> None:
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        learner = CloudLearner(CPU, arch="tiny", batch_size=8, capacity=200, out_dir=Path(tmp) / "learner")
        server = serve(learner, TOKEN, port=port)
        try:
            try:
                Link(("127.0.0.1", port), "wrong", timeout_s=2.0).call({"op": "status"})
                raise AssertionError("a wrong token was accepted")
            except ConnectionError:
                pass
            print("ok  a wrong token is turned away")

            net = NetSim(listen_port=free_port(), target_port=port)      # the Mac reaches the learner through this relay
            mac = CloudTrainer(CPU, address=("127.0.0.1", net._srv.getsockname()[1]), token=TOKEN, arch="tiny", session="s1")
            pair, joints = episode(1).images[0], np.zeros(6, np.float32)
            before, _, lag0 = mac.query_policy(pair, joints)
            assert before.shape == (8, 5, 6) and lag0 == 0.0 and not mac.stats_locked
            mac.start()
            failed = episode(9, outcome=0)
            mac.submit_episode(failed)
            assert mac.pending_uploads == 0, "a failed episode has nothing to learn from under the paper's rule"
            for eid in (1, 2):
                mac.submit_episode(episode(eid))
            wait(lambda: mac.episodes_confirmed == 2, 10, "two uploads")
            learner._take_in()       # the learner's own thread is not started here: it is stepped by hand below
            assert learner.stats_locked and learner.buffer.size == 40 and learner.buffer.success_episodes == 2
            print("ok  two episodes uploaded: 40 learn ticks on the learner; a failed episode sent nothing")

            # Stepped by hand so the weights on both sides can be compared exactly.
            learner.policy.train()
            for _ in range(5):
                assert learner.train_step() is not None
            assert learner.grad_steps == 5 and learner.version == 1
            wait(lambda: mac.weights_version == 1, 10, "the weights of block 1")
            assert mac.stats_locked and mac.grad_steps == 5 and mac.buffer_view.size == 40
            theirs = learner.policy.state_dict()
            for k, v in mac.infer_policy.state_dict().items():
                tol = 1e-3 * (1.0 + theirs[k].abs().max().item()) if v.is_floating_point() and v.numel() > 4096 else 0.0
                assert v.dtype == theirs[k].dtype and (v.double() - theirs[k].double()).abs().max().item() <= tol, k
            print("ok  weights fetched after a block of 5 steps match the learner's (large tensors to half precision, scaling exactly)")

            after, ms, lag = mac.query_policy(pair, joints)
            noise, frame = torch.randn(11, 8, 18), torch.from_numpy(pair)[None]
            a1 = mac.infer_policy.predict_chunks(frame, torch.zeros(1, 6), noise)
            learner.policy.eval()
            a2 = learner.policy.predict_chunks(frame, torch.zeros(1, 6), noise)
            learner.policy.train()
            spread = a2.std(0).mean().item()
            assert torch.isfinite(a1).all() and (a1 - a2).abs().max().item() < 0.02 * spread, ((a1 - a2).abs().max().item(), spread)
            assert lag > 0 and not np.array_equal(before, after)
            print(f"ok  same noise: a plan made here with the fetched weights matches the learner's own "
                  f"(max difference {(a1 - a2).abs().max().item():.3f} deg, where the 8 candidates spread over {spread:.0f} deg)")

            # An episode sent twice (a re-send after a dropped connection) is counted once.
            link = Link(("127.0.0.1", port), TOKEN)
            ep = episode(3)
            arrays = {"states": ep.states, "actions": ep.actions, "learn": ep.human, "images": ep.images[ep.human.astype(bool)]}
            first, _ = link.call({"op": "episode", "session": "s1", "episode_id": 3}, arrays)
            again, _ = link.call({"op": "episode", "session": "s1", "episode_id": 3}, arrays)
            assert first["new"] is True and again["new"] is False
            learner._take_in()
            assert learner.buffer.size == 60
            print("ok  a re-sent episode is not added twice")

            # The connection dies: the next call reopens it; planning never depended on it.
            link.sock.close()
            link.sock = socket.socket()          # a dead socket, as after a network drop
            head, _ = link.call({"op": "status"})
            assert head["ok"] and link.reopened == 1
            net.down = True; net.cut()           # the learner becomes unreachable
            time.sleep(1.2)
            chunks, _, lag2 = mac.query_policy(pair, joints)
            assert np.isfinite(chunks).all() and lag2 > lag and mac.weights_version == 1
            wait(lambda: not mac.link_ok and mac.fetch_failures > 0, 10, "the client to notice")
            print("ok  learner gone: plans continue on the last weights, their age grows, link_ok turns false")

            mac.save_checkpoint(Path(tmp) / "mac")
            fresh = CloudTrainer(CPU, address=None, arch="tiny")
            fresh.load_checkpoint(Path(tmp) / "mac")
            assert fresh.stats_locked and fresh.grad_steps == 5
            torch.manual_seed(1); p1 = fresh.infer_policy.predict_chunks(torch.from_numpy(pair)[None], torch.zeros(1, 6))
            torch.manual_seed(1); p2 = mac.infer_policy.predict_chunks(torch.from_numpy(pair)[None], torch.zeros(1, 6))
            assert torch.equal(p1, p2)
            try:
                CloudTrainer(CPU, address=None, arch="resnet34").load_checkpoint(Path(tmp) / "mac")
                raise AssertionError("a tiny network loaded into a ResNet-34")
            except ValueError:
                pass
            assert learner.save() and (Path(tmp) / "learner" / "policy.pt").exists()
            print("ok  the saved network reloads for evaluation without a learner; a mismatched one is refused")
            mac.stop(); net.close()
        finally:
            server.shutdown(); server.server_close()


def main() -> int:
    test_network()
    test_messages()
    test_frame_buffer_matches_the_local_buffer()
    test_round_trip()
    print("cloud baseline tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
