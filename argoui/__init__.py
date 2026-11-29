"""Argo Float Data Explorer.

The package is layered so each part can be read and tested on its own:

* pure data and science (no Streamlit): ``config``, ``catalog``, ``people``,
  ``gdac``, ``floatdata``, ``science``, ``reference``, ``rawfiles``,
  ``canyonb``
* pure figure builders: ``argoui.charts``
* the Streamlit app: ``argoui.ui`` (pages, sections, cached services, state)
"""

__version__ = "2.0.0"
