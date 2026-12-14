# Entenem com pensa una IA?

Treball de recerca que construeix una xarxa neuronal des de zero per investigar si és possible entendre completament les decisions d'una IA.

## Pregunta de recerca

> Entenem realment com pensa una IA, o és una caixa negra?

## Tecnologies

- **Python 3.10+**
- **NumPy** — operacions matricials
- **Pandas** — extreure dades per entrenar a la xarxa
- **Matplotlib** — visualització de pesos i resultats

Cap llibreria d'alt nivell (TensorFlow, PyTorch, Keras). Tot implementat manualment.

La font original dels archius utilitzats per entrenar a la IA: [MNIST-in-csv](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)

## Execució

### Requisits

**1. Descarregar python**

- **Windows**: Descarregar [python](https://www.python.org/downloads) per Windows
- **macOS**: si vas instal·lar [python](https://www.python.org/downloads) des de la web. Si el vas instal·lar amb Homebrew: `brew install python-tk`
- **Linux**: Descarrega python si no esta descarregat.
  - Fedora: `sudo dnf install python3-pillow-tk`
  - Ubuntu/Debian: `sudo apt-get install python3-pil.imagetk python3-tk`
  - Arch: `sudo pacman -S tk`

**2. Descarregar dependencies**
```bash
pip install numpy matplotlib pandas
```

**3. Execució**

Descarrega el projecte des de [Releases](https://github.com/Ercraftcitocito/TR-Xarxa_neuronal_des_de_zero/releases/latest/TR-Xarxa_neuronal_des_de_zero.zip).

  1. Executa `train.py` per entrenar la xarxa neuronal.
  2. Un cop finalitzat l'entrenament, executa `paint.py` per iniciar l'aplicació gràfica per interactuar amb la IA.

## Àmbit acadèmic

- **Matèries:** Matemàtiques, Programació
- **Nivell:** Batxillerat
