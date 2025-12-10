ENV_NAME=$1

conda create --name $ENV_NAME python=3.7 -y
eval "$(conda shell.bash hook)"
conda activate $ENV_NAME

conda install conda-forge::cmake==3.27.4 -y
conda install cudatoolkit=11.3 -y
conda install cudatoolkit-dev=11.7 -c conda-forge -y
conda install cudnn=8.2.1 -y
conda install openbabel=3.0.0 -y

pip install --upgrade pip
pip cache purge

pip install open3d==0.9.0
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu113
pip install torch-geometric==2.3.1 -f https://data.pyg.org/whl/torch-1.12.1+cu113.html
pip install pykeops==1.5

pip install pandas matplotlib jupyter pytorch-lightning==1.8.0 wandb==0.13.4 rdkit-pypi==2022.9.5 biopython==1.78 pdb-tools==2.5.0 ProDy==2.4.0
pip install plyfile==0.7.2 pyvtk==0.5.18
pip install torch-scatter==2.1.1 -f https://data.pyg.org/whl/torch-1.12.1+cu113.html
pip install chardet

conda install seaborn -y
conda install plotly -y
conda install pathlib -y
conda install requests -y
conda install rich -y
conda install -c conda-forge pymol-open-source -y
conda install tqdm -y
conda install imageio -y
conda install networkx -y
conda install scipy -y
conda install scikit-learn -y
conda install ipykernel -y
