"""About page: acknowledgements, citations, the data API and data notes."""

import streamlit as st

from .. import config

ACKNOWLEDGEMENTS = f"""
**Thank you to Argo, and to the people and nations who make it possible.**

Every profile in this tool exists because of the **International Argo Program** and
the ~30 nations: their governments, agencies, engineers, and scientists who fund,
build, deploy, recover, quality-control, and then *freely* share these floats with
the world. Sustained ocean observing on this scale is an act of international
generosity, and this tool is only a small window onto their work. **Thank you.**

> *"These data were collected and made freely available by the International Argo
> Program and the national programs that contribute to it
> (https://argo.ucsd.edu, https://www.ocean-ops.org). The Argo Program is part of
> the Global Ocean Observing System (GOOS)."*

**Please cite the data**
Argo (2026). *Argo float data and metadata from Global Data Assembly Centre
(Argo GDAC).* SEANOE. {config.ARGO_DOI_URL}

**With gratitude to the national programs and Data Assembly Centres**, including
Australia (CSIRO / BOM / IMOS), Canada (DFO / MEDS), China (SIO / CSIO), France
(Ifremer / Coriolis, CNES), Germany (BSH / GEOMAR), India (INCOIS / MoES),
Italy (OGS), Japan (JAMSTEC / JMA), South Korea (KMA / KIOST), the United Kingdom
(Met Office / BODC), the United States (NOAA / SIO), **Euro-Argo ERIC**, and every
other nation and government contributing to Argo. The full float array is a shared
gift.

**License:** Argo data are freely available under [CC BY 4.0]({config.CC_BY_URL}).
This tool applies QC filtering and computes derived quantities (TEOS-10 density,
mixed-layer depth, apparent oxygen utilization, absolute/conservative properties,
trends) that are **not official Argo products**. Data are retrieved from the Argo
GDAC.

*Built with the help of [Claude](https://claude.ai) (Anthropic). An independent,
community tool, not affiliated with or endorsed by the Argo Program.*
"""

DATA_NOTES = """
Float data is fetched on demand from the Argo GDAC when you open a float, then
cached. The GDAC is mutable (delayed-mode QC rewrites history), so the index is
refreshed daily; pin a DOI snapshot for publications.

The climatology overlay uses the **World Ocean Atlas 2023** (annual 1-degree
objectively analyzed means for temperature, salinity, oxygen, AOU and nitrate),
courtesy of [NOAA NCEI](https://www.ncei.noaa.gov/access/world-ocean-atlas-2023/);
the extracted reference profiles are also served as parquet files under this
project's data API.

Bottle-sample overlays use **GLODAPv2.2023** (Lauvset et al. 2024,
[ESSD 16, 2047-2072](https://doi.org/10.5194/essd-16-2047-2024)), courtesy of the
GLODAP group and NOAA NCEI; the slimmed bottle table is likewise served under this
project's data API. Nitrate self-consistency checks use **CANYON-B** (Bittig et al.
2018, [Front. Mar. Sci. 5:328](https://doi.org/10.3389/fmars.2018.00328));
predictions are computed in-app from the authors' published network weights and
are estimates, not measurements.
"""


def render():
    st.title("About this tool and the data")
    st.markdown(ACKNOWLEDGEMENTS)
    st.markdown(f"**Found a bug, or have a request?** [Open an issue]"
                f"({config.NEW_ISSUE_URL}) · [browse issues]({config.ISSUES_URL}). All "
                "feedback and feature requests are welcome.")
    st.subheader("Data API")
    st.markdown("Everything this tool knows is also a free **HTTP data API**: the full "
                "float and sensor index as Parquet/JSON, queryable with DuckDB or pandas, "
                "no key needed, refreshed daily. "
                f"[Documentation and examples]({config.API_DOCS_URL}).")
    st.subheader("Data notes")
    st.markdown(DATA_NOTES)
