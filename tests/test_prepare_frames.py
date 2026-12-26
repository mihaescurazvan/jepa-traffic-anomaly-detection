import zipfile

import cv2
import numpy as np

from prepare_frames import convert, init, list_frames, resize_short


def test_resize_keeps_the_whole_frame():
    img = np.zeros((720, 1280, 3), np.uint8)
    img[:, :40] = img[:, -40:] = 255
    out = resize_short(img, 256)
    assert out.shape == (256, 455, 3)
    assert out[:, 0].min() == out[:, -1].min() == 255 and out[:, 227].max() == 0
    assert resize_short(out, 512).shape == out.shape


def test_archive_to_folder(tmp_path):
    ok = cv2.imencode(".jpg", np.zeros((720, 1280, 3), np.uint8))[1].tobytes()
    with zipfile.ZipFile(tmp_path / "x.zip", "w") as z:
        z.writestr("dota/frames/a_000001/images/000001.jpg", ok)
        z.writestr("dota/frames/a_000001/images/000000.jpg", ok)
        z.writestr("dota/frames/b_000001/images/000000.jpg", b"broken")
        z.writestr("annotations/a_000001.json", "{}")
    with zipfile.ZipFile(tmp_path / "x.zip") as z:
        found = list_frames(z)
    assert {c: len(f) for c, f in found.items()} == {"a_000001": 2, "b_000001": 1}
    init(tmp_path / "x.zip")
    assert convert(("a_000001", found["a_000001"], tmp_path, 256, 95))[1:] == ({(720, 1280)}, [])
    assert len(list((tmp_path / "a_000001" / "images").glob("*.jpg"))) == 2
    assert convert(("b_000001", found["b_000001"], tmp_path, 256, 95))[2]
    assert not (tmp_path / "b_000001" / "images").exists()


def test_ucsd_labels():
    from prepare_ucsd import read_labels
    text = "TestVideoFile = {};\nTestVideoFile{end+1}.gt_frame = [61:180];\nTestVideoFile{end+1}.gt_frame = [5:90, 140:200];"
    assert read_labels(text) == [[[60, 180]], [[4, 90], [139, 200]]]
