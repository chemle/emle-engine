import numpy as np

from emle._analyzer import EMLEAnalyzer


def test_parse_pc_xyz(tmp_path):
    """
    Check that every frame of a pc.xyz file is read, with or without the blank
    line that EMLECalculator writes after each frame.
    """
    frames = [np.arange(8.0).reshape(2, 4), np.arange(12.0).reshape(3, 4) + 100]
    for sep in ("\n", ""):
        path = tmp_path / "pc.xyz"
        with open(path, "w") as f:
            for frame in frames:
                f.write(f"{len(frame)}\n")
                np.savetxt(f, frame, fmt="%14.6f")
                f.write(sep)

        charges, xyz = EMLEAnalyzer._parse_pc_xyz(path)
        assert charges.shape == (2, 3)
        assert xyz.shape == (2, 3, 3)
        for i, frame in enumerate(frames):
            n = len(frame)
            assert np.allclose(charges[i, :n], frame[:, 0])
            assert np.allclose(xyz[i, :n], frame[:, 1:])
