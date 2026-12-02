# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

import os
from importlib.metadata import requires

import datafusion_extra_functions as extra
import pytest
from packaging.requirements import Requirement

# CI sets this so a missing or mismatched datafusion-python fails the job
# instead of silently skipping every test.
_REQUIRED = os.environ.get("DATAFUSION_PYTHON_REQUIRED") == "1"


def _unavailable(reason: str) -> None:
    if _REQUIRED:
        pytest.fail(reason, pytrace=False)
    pytest.skip(reason, allow_module_level=True)


def _declared_datafusion_requirement() -> Requirement:
    for line in requires("datafusion-extra-functions") or []:
        requirement = Requirement(line)
        if requirement.name == "datafusion":
            return requirement
    raise LookupError("datafusion-extra-functions declares no datafusion requirement")


try:
    import datafusion
except ImportError:
    _unavailable("datafusion-python is not installed")

from datafusion import SessionContext, col, udaf

# The wheel is compiled against the DataFusion version its pyproject.toml
# declares; any other datafusion-python is an FFI ABI mismatch and must not be
# exercised.
_requirement = _declared_datafusion_requirement()
if not _requirement.specifier.contains(datafusion.__version__, prereleases=True):
    _unavailable(
        f"datafusion-python {datafusion.__version__} does not satisfy "
        f"'{_requirement}' and cannot load this wheel's FFI capsules"
    )


def test_mode_aggregate() -> None:
    ctx = SessionContext()
    df = ctx.from_pydict({"a": [1, 2, 2, 3]})
    mode = udaf(extra.udaf_by_name("mode"))
    result = df.aggregate([], [mode(col("a")).alias("m")]).to_pydict()
    assert result["m"] == [2]


def test_skewness_aggregate() -> None:
    ctx = SessionContext()
    df = ctx.from_pydict({"a": [1.0, 2.0, 2.0, 9.0]})
    skew = udaf(extra.udaf_by_name("skewness"))
    result = df.aggregate([], [skew(col("a")).alias("s")]).to_pydict()
    # bias-corrected sample skewness: g1 * sqrt(n*(n-1)) / (n-2)
    assert result["s"][0] == pytest.approx(1.9001038154942962, rel=1e-9)


def test_kurtosis_aggregates() -> None:
    ctx = SessionContext()
    df = ctx.from_pydict({"a": [1.0, 2.0, 3.0, 4.0]})
    exprs = [
        udaf(extra.udaf_by_name(name))(col("a")).alias(name)
        for name in ("kurtosis", "kurtosis_pop")
    ]
    result = df.aggregate([], exprs).to_pydict()
    assert result["kurtosis"][0] is not None
    assert result["kurtosis_pop"][0] is not None


def test_max_min_by_aggregate() -> None:
    ctx = SessionContext()
    df = ctx.from_pydict({"value": [10, 20, 30], "key": [2, 3, 1]})
    max_by = udaf(extra.udaf_by_name("max_by"))
    min_by = udaf(extra.udaf_by_name("min_by"))
    result = df.aggregate(
        [],
        [
            max_by(col("value"), col("key")).alias("max_value"),
            min_by(col("value"), col("key")).alias("min_value"),
        ],
    ).to_pydict()
    assert result["max_value"] == [20]
    assert result["min_value"] == [30]


def test_sql_registration() -> None:
    ctx = SessionContext()
    ctx.from_pydict({"a": [1, 2, 2, 3]}, name="t")
    ctx.register_udaf(udaf(extra.udaf_by_name("mode")))
    result = ctx.sql("SELECT mode(a) AS m FROM t").to_pydict()
    assert result["m"] == [2]
