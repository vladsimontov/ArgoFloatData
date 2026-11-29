"""Cached access to the data layer; the only module that knows about
Streamlit's caches. Public functions take plain arguments; each private
cached function is keyed by the catalog's identity (root and file time), so a
refreshed index is never served from a stale cache."""

import os

import pandas as pd
import streamlit as st

from .. import canyonb, config, fleetstats, floatdata, gdac, people, rawfiles, reference
from ..catalog import Catalog, search as _search


def today():
    return pd.Timestamp.now().normalize()


def _key():
    root = config.data_root()
    fp = os.path.join(root, "floats.parquet")
    return root, (os.path.getmtime(fp) if os.path.exists(fp) else 0.0)


@st.cache_resource(show_spinner=False, max_entries=2)
def _catalog(root, mtime):
    return Catalog.load(root)


def root():
    return config.data_root()


def catalog():
    """The float index. Shared by all sessions, so treat it as read-only."""
    return _catalog(*_key())


@st.cache_data(show_spinner=False, max_entries=64)
def _search_cached(key, query, day):
    return _search(_catalog(*key), query, day)


def search(query):
    return _search_cached(_key(), query, today())


@st.cache_data(show_spinner=False)
def _people(key):
    return people.pi_directory(_catalog(*key).sensors["pi_name"])


def pi_people():
    """(labels, {label: frozenset of raw pi_name values})."""
    return _people(_key())


@st.cache_data(show_spinner=False)
def _churn(key, day):
    return fleetstats.weekly_churn(_catalog(*key), day)


def churn():
    return _churn(_key(), today())


@st.cache_data(show_spinner=False)
def _showcase(key, day):
    return fleetstats.showcase_picks(_catalog(*key), day)


def showcase():
    return _showcase(_key(), today())


@st.cache_data(show_spinner=False)
def _history(key):
    return fleetstats.fleet_history(_catalog(*key))


def history():
    return _history(_key())


@st.cache_data(show_spinner=False)
def _activity(key, day, days):
    return fleetstats.pi_activity(_catalog(*key), _people(key)[1], day, days)


def activity(all_time):
    return _activity(_key(), today(), None if all_time else config.ACTIVE_DAYS)


# ---- per-float files ----
@st.cache_resource(show_spinner=False, max_entries=6)
def _dataset(path, mtime):
    return floatdata.open_profile_file(path)


def load_float(cat, wmo, rel):
    path = gdac.local(root(), rel)
    return floatdata.ArgoFloat(wmo=str(wmo), ds=_dataset(path, os.path.getmtime(path)),
                               path=path, row=cat.row(wmo), sensors=cat.sensors_of(wmo))


def fetch(rel, progress=None):
    return gdac.fetch(root(), rel, progress=progress)


@st.cache_data(show_spinner=False)
def _tech(path, mtime):
    return rawfiles.read_tech(path)


def tech(path):
    return _tech(path, os.path.getmtime(path))


@st.cache_data(show_spinner=False)
def _factory_calibration(path, mtime):
    import xarray as xr
    try:
        with xr.open_dataset(path, mask_and_scale=False, decode_times=False) as m:
            return floatdata.predeployment_calibration(m.load())
    except Exception:
        return []


@st.cache_data(show_spinner=False, ttl=600)
def _meta_fetch(root_dir, rel):
    # a small file, so give up fast; a failure is remembered for ten minutes
    # rather than retried (and waited on) at every rerun of the Overview
    return gdac.fetch(root_dir, rel, retries=2, timeout=20).value


def factory_calibration(dac, wmo):
    """Pre-deployment calibration rows from the float's meta.nc (fetched
    on demand), or [] when unavailable."""
    rel = gdac.meta_rel(dac, wmo)
    if _meta_fetch(root(), rel) != gdac.Fetch.OK.value or not gdac.cached_size(root(), rel):
        return []
    path = gdac.local(root(), rel)
    return _factory_calibration(path, os.path.getmtime(path))


@st.cache_data(show_spinner=False)
def woa(param, cell_lat, cell_lon):
    return reference.woa_profile(param, cell_lat, cell_lon)


@st.cache_data(show_spinner=False)
def bottles(param, lat, lon):
    return reference.glodap_near(param, lat, lon)


@st.cache_data(show_spinner="Running CANYON-B on this float's T, S and O2…")
def _canyon(path, mtime, wmo, view_label, weights):
    f = floatdata.ArgoFloat(wmo=wmo, ds=_dataset(path, mtime), path=path)
    return reference.canyonb_nitrate(f, floatdata.View(view_label), weights)


def canyon(f, view):
    """CANYON-B nitrate profile, or a str explaining why there is none. Only a
    computed profile is cached, so a failed weight download retries next run."""
    weights = canyonb.fetch_weights("NO3", os.path.join(root(), "canyonb"))
    if weights is None:
        return "Could not fetch the CANYON-B weight file; try again later."
    try:
        prof = _canyon(f.path, os.path.getmtime(f.path), f.wmo, view.value, weights)
    except Exception:
        return "CANYON-B prediction failed for this float."
    if len(prof) <= 1:
        return ("CANYON-B could not produce a profile here: not enough co-located "
                "finite T, S and O2 samples under the current data view.")
    return prof
