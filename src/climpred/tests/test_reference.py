import numpy as np
import pytest
import xarray as xr

from climpred import HindcastEnsemble, set_options


@pytest.mark.parametrize("seasonality", ["month", "season", "dayofyear", "weekofyear"])
@pytest.mark.parametrize("reference", ["persistence", "climatology", "uninitialized"])
def test_HindcastEnsemble_verify_reference(
    hindcast_hist_obs_1d, seasonality, reference
):
    with set_options(seasonality=seasonality):
        hindcast_hist_obs_1d.verify(
            metric="mse",
            comparison="e2o",
            dim="init",
            alignment="same_verifs",
            reference=reference,
        )


@pytest.mark.parametrize("comparison", ["m2m", "m2e", "m2c", "e2c"])
def test_PerfectModelEnsemble_verify_persistence_from_first_lead(
    perfectModelEnsemble_initialized_control, comparison
):
    """Test compute_persistence_from_first_lead vs compute_persistence."""
    kw = dict(
        metric="mse",
        comparison=comparison,
        dim="init" if comparison == "e2c" else ["member", "init"],
        reference=["persistence", "climatology"],
    )
    with set_options(PerfectModel_persistence_from_initialized_lead_0=True):
        new_persistence = perfectModelEnsemble_initialized_control.verify(**kw)
    with set_options(PerfectModel_persistence_from_initialized_lead_0=False):
        old_persistence = perfectModelEnsemble_initialized_control.verify(**kw)
    assert not new_persistence.sel(skill="persistence").equals(
        old_persistence.sel(skill="persistence")
    )
    assert "forecast_member" not in new_persistence.dims
    assert "forecast_member" not in old_persistence.dims


@pytest.mark.parametrize("call", ["verify", "bootstrap"])
def test_PerfectModelEnsemble_persistence_from_first_lead_warning_lead_non_zero(
    perfectModelEnsemble_initialized_control, call
):
    """Test that compute_persistence_from_first_lead warns if first lead not zero."""
    kw = dict(
        metric="mse", comparison="m2e", dim=["member", "init"], reference="persistence"
    )
    if call == "bootstrap":
        kw = dict(kw, iterations=2)
    with set_options(PerfectModel_persistence_from_initialized_lead_0=True):
        with pytest.warns(UserWarning, match="Calculate persistence from lead=1"):
            # perfectModelEnsemble_initialized_control starts with lead 1
            getattr(perfectModelEnsemble_initialized_control, call)(**kw)

        # with pytest.does_not_warn(FutureWarning):
        with xr.set_options(keep_attrs=True):
            perfectModelEnsemble_initialized_control._datasets["initialized"][
                "lead"
            ] = (
                perfectModelEnsemble_initialized_control._datasets["initialized"][
                    "lead"
                ]
                - 1
            )
        getattr(perfectModelEnsemble_initialized_control, call)(**kw)


def _toy_hindcast(nmem=10, seed=1):
    rng = np.random.default_rng(seed)
    years = np.arange(1960, 2021)
    signal = np.cumsum(rng.normal(0, 0.3, years.size))
    obs = xr.DataArray(
        signal + rng.normal(0, 1, years.size),
        dims="time",
        coords={"time": years},
        name="x",
    )
    unin = xr.DataArray(
        signal[None] + rng.normal(0, 1, (nmem, years.size)),
        dims=["member", "time"],
        coords={"member": range(nmem), "time": years},
        name="x",
    )
    inits, leads = years[:-2], [1, 2]
    init = xr.DataArray(
        np.stack(
            [
                signal[np.searchsorted(years, inits + lead)][:, None]
                + rng.normal(0, 1, (inits.size, nmem))
                for lead in leads
            ],
            1,
        ),
        dims=["init", "lead", "member"],
        coords={"init": inits, "lead": leads, "member": range(nmem)},
        name="x",
    )
    init["lead"].attrs["units"] = "years"
    he = HindcastEnsemble(init).add_observations(obs).add_uninitialized(unin)
    return he, obs, unin, years, inits, leads


def test_e2o_uninitialized_reference_uses_ensemble_mean():
    he, obs, unin, years, inits, leads = _toy_hindcast()
    skill = he.verify(
        metric="acc",
        comparison="e2o",
        dim="init",
        alignment="same_verifs",
        reference="uninitialized",
    )
    verif_years = years[
        (years >= inits.min() + max(leads)) & (years <= inits.max() + min(leads))
    ]
    expected = float(
        xr.corr(unin.mean("member").sel(time=verif_years), obs.sel(time=verif_years))
    )
    np.testing.assert_allclose(
        skill.x.sel(skill="uninitialized").values, expected, rtol=1e-6
    )


def _subdaily_hindcast(units="hours", include_init=False):
    """Each forecast verifies at 01:00, including one across each January end."""
    lead, minute = (2, 0) if units == "hours" else (90, 30)
    inits = np.array(
        [
            f"{year}-{date}T23:{minute:02d}"
            for year in (2001, 2002)
            for date in ("01-30", "01-31", "02-01")
        ],
        dtype="datetime64[ns]",
    )
    valid = inits + np.timedelta64(120 - minute, "m")
    obs = xr.DataArray(
        [0, 5, 0, 9, 0, 13, 0, 7, 0, 11, 0, 15],
        dims="time",
        coords={"time": np.column_stack((inits, valid)).ravel()},
        name="x",
    )
    leads = [0, lead] if include_init else [lead]
    init = xr.DataArray(
        np.ones((6, len(leads), 2)),
        dims=("init", "lead", "member"),
        coords={"init": inits, "lead": leads, "member": [0, 1]},
        name="x",
    )
    init.lead.attrs["units"] = units
    return HindcastEnsemble(init).add_observations(obs)


@pytest.mark.parametrize("units", ["hours", "minutes"])
@pytest.mark.parametrize(
    "grouping, expected",
    [("hour", 35 / 3), (("month", "hour"), 11 / 3), (("dayofyear", "hour"), 1)],
)
def test_subdaily_climatology_valid_time(units, grouping, expected):
    """At 01:00 the mean is 10, monthly means 6 and 12, daily means 6, 10, 14."""
    he = _subdaily_hindcast(units)
    kwargs = dict(
        comparison="e2o",
        metric="mse",
        dim="init",
        alignment="maximize",
        reference="climatology",
        climatology_groupby=grouping,
    )
    skill = he.verify(**kwargs)
    boot = he.bootstrap(**kwargs, iterations=10, resample_dim="member")
    np.testing.assert_allclose(skill.x.sel(skill="climatology"), expected)
    np.testing.assert_allclose(
        boot.x.sel(skill="climatology", results="verify skill"), expected
    )


@pytest.mark.parametrize(
    "grouping, ref", [("hour", "persistence"), ("bad", "climatology")]
)
def test_invalid_climatology_groupby(grouping, ref):
    with pytest.raises(ValueError, match="climatology_groupby"):
        _subdaily_hindcast().verify(
            comparison="e2o",
            metric="mse",
            dim="init",
            alignment="maximize",
            reference=ref,
            climatology_groupby=grouping,
        )


def test_climatology_groupby_is_local():
    he = _subdaily_hindcast()
    kwargs = dict(
        comparison="e2o",
        metric="mse",
        dim="init",
        alignment="same_inits",
        reference=["climatology", "persistence"],
    )
    with set_options(seasonality="month"):
        baseline = he.verify(**kwargs)
        hourly = he.verify(**kwargs, climatology_groupby=("month", "hour"))
        xr.testing.assert_identical(
            baseline, he.verify(**kwargs, climatology_groupby=None)
        )
    for label in ("initialized", "persistence"):
        xr.testing.assert_allclose(baseline.sel(skill=label), hourly.sel(skill=label))
    assert not baseline.sel(skill="climatology").equals(hourly.sel(skill="climatology"))


def test_climatology_groupby_with_multiple_leads():
    """Init grouping must not change how observations are pooled by valid time."""
    he = _subdaily_hindcast(include_init=True)
    kwargs = dict(
        metric="mse",
        comparison="e2o",
        alignment="same_inits",
        dim="init",
        reference="climatology",
        climatology_groupby=("month", "hour"),
    )
    skill = he.verify(**kwargs).x.sel(skill="climatology")
    np.testing.assert_allclose(skill.values, [0, 11 / 3])
    grouped = he.verify(**kwargs, groupby="month").x.sel(skill="climatology")
    np.testing.assert_allclose(grouped.sel(month=1).values, [0, 3])
    np.testing.assert_allclose(grouped.sel(month=2).values, [0, 5])


def test_hourly_sst_climatology_mse():
    """Isolate seasonal, diurnal and interannual signals on identical samples."""
    days = np.array(["2001-01-15", "2001-07-15", "2002-01-15", "2002-07-15"])
    time = (
        days.astype("datetime64[D]")[:, None] + np.arange(24).astype("timedelta64[h]")
    ).ravel()
    time = time.astype("datetime64[ns]")
    t = xr.DataArray(time, dims="time", coords={"time": time})
    seasonal = xr.where(t.dt.month == 1, 10.0, 20.0)
    diurnal = xr.where((t.dt.hour >= 6) & (t.dt.hour < 18), 2.0, -2.0)
    obs = (seasonal + diurnal + xr.where(t.dt.year == 2001, -1.0, 1.0)).rename("sst")
    forecast = (seasonal + diurnal + 0.5).rename("sst").rename(time="init")
    forecast = forecast.assign_coords(init=forecast.init - np.timedelta64(1, "h"))
    forecast = forecast.expand_dims(lead=[1], member=[0, 1])
    forecast.lead.attrs["units"] = "hours"
    he = HindcastEnsemble(forecast).add_observations(obs)
    kw = dict(
        metric="mse",
        comparison="e2o",
        dim="init",
        alignment="same_inits",
        reference="climatology",
    )
    # Monthly MSE = 2² + 1². Hourly MSE = 5² + 1². Joint MSE = 1².
    with set_options(seasonality="month", climatology_groupby=None):
        monthly = he.verify(**kw)
        with set_options(climatology_groupby="hour"):
            hourly = he.verify(**kw)
            joint = he.verify(**kw, climatology_groupby=("month", "hour"))
            with set_options(climatology_groupby=None):
                xr.testing.assert_identical(he.verify(**kw), monthly)
        xr.testing.assert_identical(he.verify(**kw), monthly)
    for score, expected in [(monthly, 5), (hourly, 26), (joint, 1)]:
        np.testing.assert_allclose(score.sst.sel(skill="climatology"), expected)
        np.testing.assert_allclose(score.sst.sel(skill="initialized"), 1.25)


def test_climatology_option_bootstrap_and_other_references():
    he = _subdaily_hindcast()
    kw = dict(metric="mse", comparison="e2o", dim="init", alignment="maximize")
    persistence = he.verify(**kw, reference="persistence")
    with set_options(climatology_groupby=("month", "hour")):
        xr.testing.assert_identical(
            persistence, he.verify(**kw, reference="persistence")
        )
        for override, expected in [(None, 11 / 3), ("hour", 35 / 3)]:
            boot = he.bootstrap(
                **kw,
                reference="climatology",
                iterations=5,
                climatology_groupby=override,
            )
            np.testing.assert_allclose(
                boot.x.sel(skill="climatology", results="verify skill"), expected
            )
    with set_options(climatology_groupby=("dayofyear", "hour")):
        daily = he.verify(**kw, reference="climatology")
        np.testing.assert_allclose(daily.x.sel(skill="climatology"), 1)
    with pytest.raises(ValueError, match="climatology_groupby"):
        set_options(climatology_groupby=("hour", "month"))
