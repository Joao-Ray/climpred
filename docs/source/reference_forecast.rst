*******************
Reference Forecasts
*******************

To quantify the quality of an initialized forecast, it is useful to judge it against
some simple reference forecast. ``climpred`` currently supports a several reference
forecasts, and we are open to adding other reference forecasts. Consider opening a
`Pull Request <contributing.html>`_ for additional references.

**Persistence Forecast**: Whatever is observed at the time of initialization is
forecasted to persist into the forecast period :cite:p:`Jolliffe2011`.
You can compute this by passing ``reference="persistence"`` into
:py:meth:`.HindcastEnsemble.verify`, :py:meth:`.HindcastEnsemble.bootstrap`,
:py:meth:`.PerfectModelEnsemble.verify` and :py:meth:`.PerfectModelEnsemble.bootstrap`.

**Damped Persistence Forecast**: (*Not Implemented*) The amplitudes of the anomalies
reduce in time exponentially at a time scale of the local autocorrelation :cite:p:`Yuan2016`.

.. math::

    v_{dp}(t) = v(0)e^{-\alpha t}

**Climatology**: The average values at the temporal forecast resolution (e.g., annual,
monthly, daily) over some long period, which is usually 30 years :cite:p:`Jolliffe2011`.
You can compute this by passing ``reference="climatology"`` into
:py:meth:`.HindcastEnsemble.verify`, :py:meth:`.HindcastEnsemble.bootstrap`,
:py:meth:`.PerfectModelEnsemble.verify` and :py:meth:`.PerfectModelEnsemble.bootstrap`.

For sub-daily hindcasts, use ``climatology_groupby`` in ``verify`` or ``bootstrap``
to compare forecasts with observations from the same hour. For example, to
allow the daily cycle to vary by month, use the following call.

.. code-block:: python

    he.verify(
        metric="mse",
        comparison="e2o",
        dim="init",
        alignment="same_inits",
        reference="climatology",
        climatology_groupby=("month", "hour"),
    )

A forecast initialized on January 31 at 23:30 with a 90-minute lead uses
February observations from 01:00 through 01:59 in the supplied time coordinate.
Use ``"hour"`` to pool this hour across all dates, or ``("dayofyear", "hour")``
to match ordinal day as well. Ordinal day 60 is February 29 in a Gregorian
leap year and March 1 in a common year. No leap-day adjustment is applied.

The reference includes the verifying observations. With one observation in
a group, its reference error is zero by construction. Consider pooling by
month and hour for short records.

Use ``set_options(climatology_groupby=...)`` to share a default across
hindcast ``verify`` and ``bootstrap`` calls. A non-None method argument takes
priority. If both are unset, the existing ``seasonality`` setting applies.
The separate ``groupby`` keyword groups initializations for scoring.

**Example — a seasonal and diurnal sea surface temperature cycle**

Sample one January day and one July day in each of two years. Start at
10 °C in January and 20 °C in July. Add 2 °C during the day and subtract
2 °C at night. For observations, subtract 1 °C in 2001 and add 1 °C in
2002. The forecast uses a constant 0.5 °C offset instead of that yearly
variation. Keep all 96 hourly samples fixed and change only the climatology.

.. code-block:: python

    import numpy as np
    import xarray as xr
    from climpred import HindcastEnsemble, set_options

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

    with set_options(seasonality="month", climatology_groupby=None):
        monthly = he.verify(**kw)
        with set_options(climatology_groupby="hour"):
            hourly = he.verify(**kw)
            joint = he.verify(**kw, climatology_groupby=("month", "hour"))

    for score in (monthly, hourly, joint):
        print(
            score.sst.sel(skill="initialized").item(),
            score.sst.sel(skill="climatology").item(),
        )

The first column printed is forecast MSE and the second is reference MSE,
both in °C². The forecast MSE stays at 1.25 in all three cases.

* Monthly grouping gives a reference MSE of 5 (diurnal and interannual residuals).
* Hourly grouping gives 26 because it pools January and July.
* Month and hour together give 1, leaving only year-to-year variation.

The forecast beats the monthly baseline but loses to the month-hour
baseline on these synthetic data. These are in-sample comparisons.

**Uninitialized**: Uninitialized ensembles are generated by perturbing initial
conditions only at one point in the historical run.
These are generated via micro (round-off error perturbations) or macro (starting from
completely different restart files) methods. Uninitialized ensembles are used to
approximate the magnitude of internal climate variability and to confidently extract
the forced response (ensemble mean) in the climate system. In ``climpred``, we use
uninitialized ensembles as a baseline for how important (reoccurring) initializations
are for lending predictability to the system.
You can compute this by passing ``reference="uninitialized"`` into
:py:meth:`.HindcastEnsemble.verify`, :py:meth:`.HindcastEnsemble.bootstrap`,
:py:meth:`.PerfectModelEnsemble.verify` and :py:meth:`.PerfectModelEnsemble.bootstrap`.
Some modeling centers (such as NCAR)
provide a dynamical uninitialized ensemble (the CESM Large Ensemble) along with their
initialized prediction system (the CESM Decadal Prediction Large Ensemble).
Use :py:meth:`.HindcastEnsemble.add_uninitialized` or
:py:meth:`.PerfectModelEnsemble.add_uninitialized`.
This could be, for example, output from an ``uninitialized`` Large Ensemble.
If ``uninitialzed`` isn't available, one can run
:py:meth:`.HindcastEnsemble.generate_uninitialized` or
:py:meth:`.PerfectModelEnsemble.generate_uninitialized`, which
resamples the ``initialized`` from :py:class:`.HindcastEnsemble` or
``control`` from :py:class:`.PerfectModelEnsemble` to an
``uninitialized`` forecast.

**Random Mechanism**: (*Not Implemented*) A probability distribution is assigned to the
possible range of the variable being forecasted, and a sequence of forecasts is
produced by taking a sequence of independent values from that distribution
:cite:p:`Jolliffe2011`. This would be similar to computing an ``uninitialized``
forecast.

References
##########

.. bibliography::
  :filter: docname in docnames
