  1. Clone the repository

  git clone https://github.com/yifei28/3D-Mito-Analyzer.git
  cd 3D-Mito-Analyzer

  2. Download model weights

  - Download U-RNet+.hdf5 from https://zenodo.org/records/10889134
  - Place it in model/ directory

  3. Download function prediction models (if using function prediction)

  - Download cell-line specific models from Zenodo
  - Place in model/{cell_line}/ directories (HeLa, HepG2, U87, L02, 143B)

  4. Deploy with Docker (Recommended)

  docker-compose up --build -d
  Access at http://localhost:8501

  OR

  4. Deploy without Docker (Manual setup)

  # Install Python 3.10
  pip install -r requirements.txt

  # Run Streamlit
  streamlit run app.py