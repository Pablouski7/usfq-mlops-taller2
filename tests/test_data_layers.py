import pandas as pd

from taller1.config import EXPECTED_SILVER_SHA256, SILVER
from taller1.utils import sha256_file


def test_silver_identico_a_la_version_con_iteraciones():
    got = {n: sha256_file(SILVER / n) for n in EXPECTED_SILVER_SHA256}
    assert got == EXPECTED_SILVER_SHA256


def test_gold_en_disco_igual_al_reconstruido_desde_silver():
    from taller1.data.gold import build_gold, load_gold
    built, disk = build_gold().reset_index(drop=True), load_gold().reset_index(drop=True)
    assert list(built.columns) == list(disk.columns)
    pd.testing.assert_frame_equal(built, disk, check_dtype=False, check_exact=True)
