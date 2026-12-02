Case studies
============

The case studies are complete, applied analyses on real air-quality data.
Each one walks through a full workflow (data preparation, mesh and
covariance setup, estimation, inference and prediction) with the
explanation, the code and its output on a single page.

The pages are Jupyter notebooks generated from the scripts in the
`case_studies/ <https://github.com/jacopoRodeschini/geossm/tree/develop/case_studies>`_
directory and executed on a GPU. The outputs shown are the stored results
of that run; the documentation build does not re-run them. You can run
each script directly, cell by cell in VS Code or Jupyter (``# %%`` cell
markers), or download the notebook.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Agrimonia: bivariate PM10 / PM2.5
      :link: case_studies/LRSSM_agri_PM10_PM25
      :link-type: doc

      Bivariate low-rank model of daily PM10 and PM2.5 in Lombardy
      (2019–2020), with standard errors and monthly PM10 maps predicted on
      a regular grid.

   .. grid-item-card:: GRINS: CPU vs GPU benchmark
      :link: case_studies/LRSSM_grins_PM10_benchmark
      :link-type: doc

      The same PM10 model over Italy (2023) fitted on CPU and GPU for three
      mesh sizes, comparing EM runtimes and fit quality.

Download the notebooks:
:download:`LRSSM_agri_PM10_PM25.ipynb <case_studies/LRSSM_agri_PM10_PM25.ipynb>`,
:download:`LRSSM_grins_PM10_benchmark.ipynb <case_studies/LRSSM_grins_PM10_benchmark.ipynb>`.

.. toctree::
   :hidden:

   case_studies/LRSSM_agri_PM10_PM25
   case_studies/LRSSM_grins_PM10_benchmark

Regenerating the notebooks
--------------------------

After editing a case-study script, regenerate its notebook from the
repository root, in an environment with a GPU-enabled JAX and the docs
extras installed (``pip install -e ".[docs]"``):

.. code-block:: bash

   case_studies/build_notebooks.sh                         # all case studies
   case_studies/build_notebooks.sh LRSSM_agri_PM10_PM25    # just one

The script converts each ``case_studies/<name>.py`` to
``docs/source/case_studies/<name>.ipynb`` with
`jupytext <https://jupytext.readthedocs.io/>`_ and executes it in place.
Commit the resulting notebook together with the script.
