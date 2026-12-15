# Laboratorio 03: Ensambles y validación

Pipeline académico que compara **Random Forest**, **AdaBoost** y **Gradient Boosting** sobre embeddings **PCA**, **LDA** y **Fisherfaces**, en las bases **Olivetti** y **LFW**. También compara `GridSearchCV` (12 candidatos) con `RandomizedSearchCV` (6 candidatos) en macro-F1 y en tiempo.

Pregunta de trabajo: dada una fotografía nueva de una persona conocida, ¿qué combinación de representación y ensamble reconoce mejor su identidad? ¿Cuánto se gana al explorar todos los candidatos frente a explorar solo la mitad?

## Requisitos

- [Conda](https://docs.conda.io/) (Miniconda o Anaconda).
- Conexión a internet en la primera ejecución, para descargar Olivetti y LFW en `data/cache/`.
- Uso académico de Olivetti y LFW, citando a scikit-learn y a las fuentes originales de las fotografías.

## Instalación

El entorno oficial es `environment.yml`. No use `pip install` ni `requirements.txt`.

```bash
conda env create -f environment.yml
conda activate lab-ensambles-faciales
```

Para recrearlo: `conda env update -f environment.yml --prune`.

El protocolo experimental se fijo: semilla 42, 24 % de TEST y 3 folds. La cache se guarda por defecto en `data/cache`. Para cambiar unicamente la ruta de cache: `cp .env.example .env` y edite `SKLEARN_DATA_HOME`. 

## Cómo ejecutar

Desde la raíz del repositorio, con el entorno activado:

```bash
python main.py olivetti       # 18 búsquedas sobre Olivetti
python main.py lfw            # 18 búsquedas sobre LFW
python main.py experimentos   # ambas bases (36 búsquedas)
python main.py resumen        # imprime la tabla y la comparación Grid vs Random ya guardadas
python main.py figuras        # regenera las figuras desde los CSV guardados, sin entrenar
streamlit run app.py          # interfaz web (requiere haber ejecutado main.py)
pytest                        # pruebas unitarias y de integración (~2 min, datos sintéticos)
```

Al cargar, la salida esperada es:

- Olivetti: `TRAIN=300, TEST=100, C=40`.
- LFW: `TRAIN=2079, TEST=694, C=50` (fotos de 62×47 píxeles).

## Protocolo

1. **Split fijo.** 75 % TRAIN y 25 % TEST, estratificado por identidad con semilla 42. Se usan los mismos índices para los 18 pipelines de una base.
2. **Validación cruzada.** `StratifiedKFold(3, shuffle=True, random_state=42)` dentro de TRAIN. Se usan los mismos tres folds para todas las búsquedas.
3. **Pipeline sin fuga.** La búsqueda recibe los píxeles de TRAIN. `Pipeline([("embedding", T), ("clasificador", f)])` vuelve a aprender la representación y el ensamble en cada fold.
4. **Representaciones fijas:**
   - PCA con 20 componentes (`svd_solver="full"`).
   - LDA con `min(20, C − 1)` componentes (`solver="svd"`).
   - Fisherfaces: PCA(100) seguido de LDA(`min(20, C − 1)`).
5. **Búsquedas:**
   - Métricas: macro-F1 y accuracy, con `refit="f1_macro"`.
   - Parámetros comunes: `n_jobs=1`, `error_score="raise"` y `return_train_score=True`.
   - Random usa `n_iter=6` y `random_state=42`, sobre el mismo espacio de 12 candidatos.
6. **TEST al final:** TEST se consulta solo cuando terminaron las 18 búsquedas de la base, y nunca se usa para seleccionar.
7. **Tiempos:** `perf_counter()` mide el tiempo real transcurrido de la búsqueda y de la predicción en TEST por separado.

| Ensamble | Espacio de búsqueda (12 candidatos) | Parámetros fijos |
| --- | --- | --- |
| Random Forest | `n_estimators`: 100, 200 · `max_depth`: 10, 20, None · `min_samples_leaf`: 1, 2 | `bootstrap=True`, `max_features="sqrt"`, `random_state=42` |
| AdaBoost | `n_estimators`: 100, 200 · `learning_rate`: 0.05, 0.1, 1.0 · `estimator__max_depth`: 1, 2 | `DecisionTreeClassifier(random_state=42)`, `random_state=42` |
| Gradient Boosting | `n_estimators`: 50, 100 · `learning_rate`: 0.05, 0.1 · `max_depth`: 1, 2, 3 | `loss="log_loss"`, `subsample=1.0`, `random_state=42` |

Presupuesto por base: 486 ajustes de CV más 18 reajustes, es decir, 504 ajustes de pipelines.

## Resultados que se guardan

| Ruta | Contenido |
| --- | --- |
| `data/resultados/comparacion_grid_random.csv` | Ganancia de macro-F1 de Grid sobre Random, ahorro de tiempo (s y %), si ambos eligieron los mismos hiperparámetros y si Random igualó el mejor macro-F1 de CV (tolerancia absoluta de `1e-12`) |
| `data/resultados/comparacion_grid_random.csv` | Ganancia de macro-F1 de Grid sobre Random, ahorro de tiempo (s y %) y si Random encontró el mismo óptimo |
| `data/resultados/<base>/cv_results/*.csv` | `cv_results_` completos de cada búsqueda, con los candidatos que evaluó Random |
| `data/resultados/<base>/confusion/*.csv` | Matriz de confusión en TEST |
| `data/resultados/<base>/errores/*.csv` | Aciertos, errores, precisión, recall y F1 por identidad, y con quién se confunde más |
| `data/resultados/<base>/particion.json` | Semilla, índices TRAIN/TEST, índices de los 3 folds y nombres de las identidades |
| `data/resultados/<base>/entorno.json` | Equipo (CPU, núcleos, memoria), versiones de Python y paquetes, protocolo y duración |
| `data/modelos/<base>/*.joblib` | Pipeline ganador reajustado con todo TRAIN, junto con sus metadatos |
| `figuras/<base>/*.png` | Macro-F1 y tiempo de Grid frente a Random, y la confusión del mejor pipeline según CV |

## Interfaz web

`streamlit run app.py` permite:

- Elegir Olivetti o LFW, la representación, el ensamble y la estrategia de búsqueda.
- Elegir una fotografía de TEST, con un filtro para ver todas, solo los aciertos o solo los errores.

La pantalla muestra:

- La foto, la identidad real, la identidad predicha y si es acierto o error.
- Las probabilidades de todas las identidades.
- Las métricas del pipeline.

El pipeline se carga ya entrenado desde `data/modelos/` y nunca se reajusta. Si falta, la interfaz indica qué comando ejecutar. La pestaña *Resultados de la base* muestra la tabla de las 18 búsquedas y las figuras.

Qué significa la probabilidad en cada ensamble:

- **Random Forest:** promedio de las probabilidades de los árboles.
- **Gradient Boosting:** softmax de las puntuaciones de cada identidad.
- **AdaBoost (SAMME):** votos ponderados normalizados. No es una probabilidad calibrada.

## Pruebas

`pytest` ejecuta el protocolo completo (18 búsquedas) sobre una base sintética pequeña. Comprueba que:

- TRAIN, TEST y los folds son disjuntos, estratificados y reproducibles.
- Cada espacio tiene 12 candidatos y Random toma 6 de ellos.
- Grid iguala o supera el mejor CV de Random.
- Todos los artefactos se guardan, incluidos los índices y el entorno.
- Los `.joblib` predicen el mismo macro-F1 de TEST que el resumen, sin modificarse.
- La interfaz no entrena modelos faltantes y la página se renderiza sin errores.

## Estructura del repositorio

```
main.py                         Experimentos y resumen por consola
app.py                          Interfaz Streamlit
environment.yml                 Entorno conda (versiones fijadas)
src/config.py                   Rutas, semillas y protocolo
src/pipeline.py                 PipelineExperimentos: split → búsquedas → TEST → persistencia
src/datos/                      Olivetti, LFW y división estratificada
src/embeddings/fabrica.py       PCA, LDA y Fisherfaces
src/clasificadores/fabrica.py   Random Forest, AdaBoost y Gradient Boosting
src/optimizacion/               Espacios y GridSearchCV / RandomizedSearchCV
src/evaluacion/                 Métricas, persistencia y figuras
src/interfaz/servicio.py        Predicción con pipelines guardados
tests/                          Pruebas unitarias y de integración
data/                           Caché, modelos y resultados (generados)
figuras/                        Figuras (generadas)
```

## Ética

- El análisis es académico y no justifica vigilancia ni garantiza rendimiento en poblaciones nuevas.
- Use Olivetti y LFW respetando sus condiciones y cite las fuentes.
- No cargue fotografías personales sin autorización, ni infiera atributos sensibles. Los rostros son datos biométricos.
- Un acierto en este conjunto de prueba no demuestra que el sistema reconozca a otras personas.
