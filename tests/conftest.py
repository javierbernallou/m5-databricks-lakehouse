import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


@pytest.fixture(scope="session")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("m5")


@pytest.fixture(scope="session")
def spark(workdir):
    os.environ["PYSPARK_PYTHON"] = sys.executable
    from pyspark.sql import SparkSession
    session = (SparkSession.builder.master("local[2]")
               .config("spark.sql.shuffle.partitions", "4")
               .config("spark.sql.warehouse.dir", str(workdir / "warehouse"))
               .config("spark.sql.catalogImplementation", "in-memory")
               .config("spark.ui.enabled", "false").getOrCreate())
    yield session
    session.stop()
