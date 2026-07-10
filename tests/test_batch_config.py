from pathlib import Path

import numpy as np
import pytest

from maxwell_fdtd.batch_config import (
    BatchConfig,
    DatasetConfig,
    ExpandedCase,
    UniformSweep,
    ValueSweep,
    load_batch_config,
    expand_batch_cases,
    materialize_case_config,
    materialize_and_validate_cases,
)
from maxwell_fdtd.config import FDTDConfig, load_config

BATCH_CONFIG = Path("configs/lens_sweep_v1.yaml")
V2_BATCH_CONFIG = Path("configs/lens_sweep_v2.yaml")
BASE_CONFIG = load_config(Path("configs/fdtd_lens.yaml"))


def test_loads_dataset_and_base_config():
    batch = load_batch_config(BATCH_CONFIG)

    assert batch.dataset.name == "lens_sweep_v1"
    assert batch.dataset.output == "data/lens_sweep_v1.h5"
    assert batch.base_config == "configs/fdtd_lens.yaml"


def test_expanded_case_count_is_900():
    cases = expand_batch_cases(load_batch_config(BATCH_CONFIG))

    assert len(cases) == 900
    assert [c.case_id for c in cases] == list(range(900))


def test_incident_angle_values():
    cases = expand_batch_cases(load_batch_config(BATCH_CONFIG))

    angles = sorted({c.overrides["source.incident_angle_deg"] for c in cases})
    assert angles == [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70]


def test_wavelength_values():
    cases = expand_batch_cases(load_batch_config(BATCH_CONFIG))

    wavelengths = sorted({c.overrides["source.wavelength_um"] for c in cases})
    assert wavelengths == [0.95, 1.25, 1.55]


def test_epsilon_values():
    cases = expand_batch_cases(load_batch_config(BATCH_CONFIG))

    epsilons = sorted({c.overrides["materials.epsilon_lens"] for c in cases})
    assert epsilons == [2.4964]


def test_aperture_values_are_reproducible_and_in_range():
    cases = expand_batch_cases(load_batch_config(BATCH_CONFIG))

    apertures = [c.overrides["lens.aperture_um"] for c in cases]
    expected = np.random.default_rng(42).uniform(3.0, 4.2, 20)

    # The same 20 global aperture values are reused across all combinations.
    unique_apertures = []
    for value in apertures:
        if value not in unique_apertures:
            unique_apertures.append(value)
    assert len(unique_apertures) == 20
    np.testing.assert_allclose(np.asarray(unique_apertures), expected)

    assert all(3.0 <= a <= 4.2 for a in apertures)


def test_aperture_reused_across_all_combinations():
    cases = expand_batch_cases(load_batch_config(BATCH_CONFIG))

    apertures = [c.overrides["lens.aperture_um"] for c in cases]
    # 900 cases, 45 wavelength/angle combinations per aperture.
    assert len(apertures) == 900
    assert all(apertures[i] == apertures[45 * (i // 45)] for i in range(900))


def test_case_order_aperture_outer_wavelength_middle_angle_inner():
    cases = expand_batch_cases(load_batch_config(BATCH_CONFIG))

    # Outer loop: aperture (20). Middle: wavelength (3). Inner: incident angle (15).
    first_block = cases[:15]
    assert all(c.overrides["lens.aperture_um"] == cases[0].overrides["lens.aperture_um"] for c in first_block)
    assert all(c.overrides["source.wavelength_um"] == cases[0].overrides["source.wavelength_um"] for c in first_block)
    angles_in_order = [c.overrides["source.incident_angle_deg"] for c in first_block]
    assert angles_in_order == [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70]

    # Moving to the next wavelength after the inner angle loop completes.
    assert cases[15].overrides["source.wavelength_um"] != cases[0].overrides["source.wavelength_um"]
    assert cases[15].overrides["lens.aperture_um"] == cases[0].overrides["lens.aperture_um"]

    # Moving to the next aperture after the middle wavelength loop completes.
    assert cases[45].overrides["lens.aperture_um"] != cases[0].overrides["lens.aperture_um"]


def test_case_order_ignores_batch_yaml_key_order(tmp_path):
    shuffled = tmp_path / "shuffled.yaml"
    shuffled.write_text(
        """
base_config: configs/fdtd_lens.yaml

dataset:
  name: shuffled
  output: data/shuffled.h5

sweep:
  source.incident_angle_deg:
    range:
      start: 0
      stop: 5
      step: 5

  materials.epsilon_lens:
    values: [2.25]

  source.wavelength_um:
    values: [1.55, 1.25]

  lens.aperture_um:
    values: [4.0, 3.5]
""",
        encoding="utf-8",
    )

    cases = expand_batch_cases(load_batch_config(shuffled))

    assert len(cases) == 8
    assert [c.case_id for c in cases] == list(range(8))
    assert [
        (
            c.overrides["lens.aperture_um"],
            c.overrides["source.wavelength_um"],
            c.overrides["source.incident_angle_deg"],
            c.overrides["materials.epsilon_lens"],
        )
        for c in cases
    ] == [
        (4.0, 1.55, 0.0, 2.25),
        (4.0, 1.55, 5.0, 2.25),
        (4.0, 1.25, 0.0, 2.25),
        (4.0, 1.25, 5.0, 2.25),
        (3.5, 1.55, 0.0, 2.25),
        (3.5, 1.55, 5.0, 2.25),
        (3.5, 1.25, 0.0, 2.25),
        (3.5, 1.25, 5.0, 2.25),
    ]


def test_materialize_case_applies_overrides():
    cases = expand_batch_cases(load_batch_config(BATCH_CONFIG))

    materialized = materialize_case_config(BASE_CONFIG, cases[0])

    assert materialized.lens.aperture_um == pytest.approx(cases[0].overrides["lens.aperture_um"])
    assert materialized.source.wavelength_um == pytest.approx(cases[0].overrides["source.wavelength_um"])
    assert materialized.source.incident_angle_deg == pytest.approx(cases[0].overrides["source.incident_angle_deg"])
    assert materialized.materials.epsilon_lens == pytest.approx(cases[0].overrides["materials.epsilon_lens"])


def test_every_lens_sweep_v1_case_is_valid():
    cases = expand_batch_cases(load_batch_config(BATCH_CONFIG))

    materialized = materialize_and_validate_cases(BASE_CONFIG, cases)

    assert len(materialized) == 900


def test_invalid_sweep_raises_before_simulation(tmp_path):
    bad_batch = BatchConfig(
        base_config="configs/fdtd_lens.yaml",
        dataset=DatasetConfig(name="bad", output="data/bad.h5"),
        sweep={"lens.aperture_um": ValueSweep(values=(10.0,))},
    )
    cases = expand_batch_cases(bad_batch)

    with pytest.raises(ValueError) as excinfo:
        materialize_and_validate_cases(BASE_CONFIG, cases)

    message = str(excinfo.value)
    assert "case_id" in message
    assert "0" in message
    assert "10.0" in message


# --- issue #27: 加密 incident-angle 数据集 v2（denser-angle 巩固）---


def test_v2_expanded_case_count_is_1560():
    cases = expand_batch_cases(load_batch_config(V2_BATCH_CONFIG))

    assert len(cases) == 1560
    assert [c.case_id for c in cases] == list(range(1560))


def test_v2_incident_angle_values():
    cases = expand_batch_cases(load_batch_config(V2_BATCH_CONFIG))

    angles = sorted({c.overrides["source.incident_angle_deg"] for c in cases})
    expected = [
        0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25, 27.5, 30, 32.5, 35,
        37.5, 40, 42.5, 45, 47.5, 50, 52.5, 55, 60, 65, 70,
    ]
    assert len(expected) == 26
    assert angles == expected


def test_v2_test_angles_are_60_65_70():
    # test split holds out incident_angle >= 60 (parameter_held_out); the only
    # angles at or above the threshold are exactly {60, 65, 70}, matching v1
    # case-for-case so the headline extrapolation metric stays comparable to A/B.
    cases = expand_batch_cases(load_batch_config(V2_BATCH_CONFIG))

    angles = {c.overrides["source.incident_angle_deg"] for c in cases}
    test_angles = sorted(a for a in angles if a >= 60.0)
    assert test_angles == [60, 65, 70]


def test_v2_train_angles_are_denser_below_60():
    # Only the <60° side is densified: 0–55° step 2.5° = 23 train angles, with the
    # 55->60° extrapolation span unchanged from v1.
    cases = expand_batch_cases(load_batch_config(V2_BATCH_CONFIG))

    angles = {c.overrides["source.incident_angle_deg"] for c in cases}
    train_angles = sorted(a for a in angles if a < 60.0)
    expected = [
        0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25, 27.5, 30, 32.5, 35,
        37.5, 40, 42.5, 45, 47.5, 50, 52.5, 55,
    ]
    assert len(expected) == 23
    assert train_angles == expected


def test_v2_aperture_axis_is_unchanged_from_v1():
    # Consolidation invariant: only the incident-angle axis is densified; the
    # aperture sweep (uniform seed=42) must be byte-for-byte identical to v1.
    v1_apertures = [c.overrides["lens.aperture_um"] for c in expand_batch_cases(load_batch_config(BATCH_CONFIG))]
    v2_apertures = [c.overrides["lens.aperture_um"] for c in expand_batch_cases(load_batch_config(V2_BATCH_CONFIG))]

    v1_unique = []
    for value in v1_apertures:
        if value not in v1_unique:
            v1_unique.append(value)
    v2_unique = []
    for value in v2_apertures:
        if value not in v2_unique:
            v2_unique.append(value)
    assert len(v1_unique) == 20
    np.testing.assert_allclose(np.asarray(v2_unique), np.asarray(v1_unique))


def test_v2_wavelength_and_epsilon_unchanged_from_v1():
    v1 = expand_batch_cases(load_batch_config(BATCH_CONFIG))
    v2 = expand_batch_cases(load_batch_config(V2_BATCH_CONFIG))

    assert sorted({c.overrides["source.wavelength_um"] for c in v2}) == [0.95, 1.25, 1.55]
    assert sorted({c.overrides["materials.epsilon_lens"] for c in v2}) == [2.4964]


def test_v2_case_order_aperture_outer_wavelength_middle_angle_inner():
    cases = expand_batch_cases(load_batch_config(V2_BATCH_CONFIG))

    # Outer loop: aperture (20). Middle: wavelength (3). Inner: incident angle (26).
    first_block = cases[:26]
    assert all(c.overrides["lens.aperture_um"] == cases[0].overrides["lens.aperture_um"] for c in first_block)
    assert all(c.overrides["source.wavelength_um"] == cases[0].overrides["source.wavelength_um"] for c in first_block)
    angles_in_order = [c.overrides["source.incident_angle_deg"] for c in first_block]
    assert angles_in_order == [
        0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25, 27.5, 30, 32.5, 35,
        37.5, 40, 42.5, 45, 47.5, 50, 52.5, 55, 60, 65, 70,
    ]

    # Moving to the next wavelength after the inner angle loop completes (26 cases).
    assert cases[26].overrides["source.wavelength_um"] != cases[0].overrides["source.wavelength_um"]
    assert cases[26].overrides["lens.aperture_um"] == cases[0].overrides["lens.aperture_um"]

    # Moving to the next aperture after the middle wavelength loop completes (78 cases).
    assert cases[78].overrides["lens.aperture_um"] != cases[0].overrides["lens.aperture_um"]


def test_every_lens_sweep_v2_case_is_valid():
    cases = expand_batch_cases(load_batch_config(V2_BATCH_CONFIG))

    materialized = materialize_and_validate_cases(BASE_CONFIG, cases)

    assert len(materialized) == 1560
