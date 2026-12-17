import tempfile
from pathlib import Path

import numpy as np

from animation.procedural import generate_procedural_motion
from backend.services.character_analysis import _read_glb_json, analyze_character
from backend.services.glb_test_character import write_test_glb
from backend.services.glb_preview import prepare_glb_preview


def motion():
    return generate_procedural_motion(
        "become extremely angry, clench both fists and stomp twice",
        4.0,
        30,
        "Extremely angry",
        0.95,
        "cartoon",
        True,
        True,
        True,
        False,
        False,
        42,
    )


def test_motion_shape():
    result = motion()
    assert result["body_rotations"].shape == (120, 55, 6)
    assert result["root_translation"].shape == (120, 3)
    assert result["facial_weights"].shape[0] == 120
    assert result["body_mask"].shape == (120, 55)


def test_deterministic_motion():
    a = motion()
    b = motion()
    np.testing.assert_array_equal(a["body_rotations"], b["body_rotations"])
    np.testing.assert_array_equal(a["facial_weights"], b["facial_weights"])


def test_character_analysis():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "test.glb"
        write_test_glb(path)
        manifest = analyze_character(path)
    assert manifest["character_type"] == "fully_rigged"
    assert manifest["skeleton"]["bone_count"] == 2
    assert manifest["facial_blend_shapes"]
    assert manifest["texture_count"] == 1
    assert manifest["image_count"] == 1


def test_target_accessor_semantics_are_not_blend_shape_names():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "test.glb"
        write_test_glb(path, with_morph_names=False)
        manifest = analyze_character(path)
    assert manifest["facial_blend_shapes"] == []
    assert manifest["capabilities"]["facial_animation"] is False


def test_eye_bones_alone_do_not_enable_facial_animation():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "test.glb"
        write_test_glb(path, with_morph_names=False, face_bone_name="LeftEye")
        manifest = analyze_character(path)
    assert manifest["facial_bones"] == []
    assert manifest["capabilities"]["facial_animation"] is False


def test_non_facial_morph_target_does_not_enable_facial_animation():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "test.glb"
        write_test_glb(path, target_names=["bodyMuscle"])
        manifest = analyze_character(path)
    assert manifest["morph_targets"] == ["bodyMuscle"]
    assert manifest["facial_blend_shapes"] == []
    assert manifest["capabilities"]["facial_animation"] is False


def test_preview_converts_legacy_specular_glossiness_and_preserves_original():
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "model.glb"
        write_test_glb(source)
        original_bytes = source.read_bytes()
        preview = prepare_glb_preview(source)
        converted = analyze_character(preview)
        preview_json = _read_glb_json(preview)
        source_bytes_after = source.read_bytes()

    assert preview != source
    assert source_bytes_after == original_bytes
    material = preview_json["materials"][0]
    assert material["pbrMetallicRoughness"]["baseColorTexture"] == {"index": 0}
    assert material["pbrMetallicRoughness"]["roughnessFactor"] == 0.75
    assert "KHR_materials_pbrSpecularGlossiness" not in preview_json["extensionsRequired"]
    assert converted["texture_count"] == 1
