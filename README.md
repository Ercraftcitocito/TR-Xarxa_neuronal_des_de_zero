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

## Execució

### Requisits

1. Descarregar [python](https://www.python.org/downloads) per Windows

2. Descarregar dependencies:
```bash
pip install numpy matplotlib pandas
```
## Dependències del sistema

Aquest projecte fa servir `tkinter`.

- **Windows**: no cal fer res, ja ve inclòs amb Python.
- **macOS**: si vas instal·lar Python des de python.org, no cal fer res. Si el vas instal·lar amb Homebrew: `brew install python-tk`
- **Linux**:
  - Fedora: `sudo dnf install python3-pillow-tk`
  - Ubuntu/Debian: `sudo apt-get install python3-pil.imagetk python3-tk`
  - Arch: `sudo pacman -S tk`

3. Afegeix aquests [archius .csv](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv) a la carpeta anomenada MNIST.

## Àmbit acadèmic

- **Matèries:** Matemàtiques, Programació
- **Nivell:** Batxillerat
- **Autor:** Eric Vilarrubla
