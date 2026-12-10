# Laboratorio: Ensambles y Validación
Pipeline académico para comparar **Random Forest**, **AdaBoost** y **Gradient Boosting** con embeddings **PCA**, **LDA** y **Fisherfaces**, sobre **Olivetti** y **LFW**.

La pregunta de trabajo es si una fotografía nueva corresponde a una identidad ya conocida y cuánto se gana en macro-F1 al explorar más configuraciones de hiperpárametros. Se compara `GridSearchCV` con `RandomizedSearchCV` en calidad predictiva y tiempo de búsqueda.

## Requisitos

- [Conda](https://docs.conda.io/) (Miniconda o Anaconda)
- Uso académico de Olivetti y LFW, con atribución a scikit-learn y a las fuentes originales de las fotografías

## Entorno conda

No use `pip install` ni `requirements.txt`. El entorno oficial es `environment.yml`.

```bash
conda env create -f environment.yml
conda activate lab-ensambles-faciales
```

Para recrearlo:

```bash
conda env update -f environment.yml --prune
```

Los valores por defecto (semilla 42, 25 % de prueba, caché en `data/cache`) alcanzan para ejecutar el laboratorio. Si quiere cambiarlos:

```bash
cp .env.example .env
```

## Cómo ejecutar

Desde la raíz del repositorio, con el entorno activado:

```bash
python main.py olivetti       # 18 búsquedas sobre Olivetti
python main.py lfw            # 18 búsquedas sobre LFW
python main.py experimentos   # Olivetti y LFW
streamlit run app.py          # Reconocimiento sobre fotos de prueba
```

El flujo de ensambles y búsquedas está en desarrollo; los comandos anteriores indican el uso previsto una vez completada la implementación.

La primera ejecucción descarga las bases en `data/cache/`. TRAIN aprende la transformación y el clasificador dentro de cada fold. TEST solo se utiliza para evaluar los pipelines ya ajustados.

Salida esperada al cargar Olivetti: `X (400, 4096)`, train `(300, 4096)`, test `(100, 4096)`.
En LFW: `X (2773, 2914)` con 50 identidades (mínimo 20 fotos por identidad). La primera ejecución descarga LFW en `data/cache/`.

## Qué está implementado

| Módulo | Estado | Qué hace |
| --- | --- | --- |
| `src/datos/olivetti.py` | Listo | 400 fotos, 40 identidades, 64×64 |
| `src/datos/lfw.py` | Listo | Hasta 50 identidades con al menos 20 fotos |
| `src/datos/division.py` | Por ampliar | Split estratificado, índices disjuntos y tres folds |
| `src/embeddings/pca.py` | Por adaptar | PCA de 20 componentes |
| `src/embeddings/lda.py` | Por adaptar | LDA con `solver="svd"`; `d = min(20, C - 1)` |
| `src/embeddings/fisherfaces.py` | Por adaptar | PCA de 100 componentes seguido de LDA |
| `src/clasificadores/` | Pendiente | Random Forest, AdaBoost y GradientBoosting |
| `src/pipeline.py` | Por adaptar | Pipeline de embedding y ensamble; búsqueda con CV | 
| `src/evaluacion/` | Por ampliar | Accuracy, macro-F1, confusión, tiempos de búsqueda y predicción |
| `src/interfaz/` y `app.py` | Por adaptar | Foto de prueba de Olivetti o LFW, acierto y probabilidad |

## Protocolo

- Semilla `42` y `test_size=0.25`, con `stratify=y`.
- Validación cruzada con `StratifiedKFold(3, shuffle=True, random_state=42)`. Se reutilizan los mismos índices de TRAIN, TEST y folds en cada base.
- Dimensiones fijas: PCA de 20 componentes (`svd_solver="full"`), LDA de `min(20, C - 1)` componentes y Fisherfaces con PCA de 100 componentes.
- La búsqueda recibe los píxeles de TRAIN. El `Pipeline` ajusta el embedding y el clasificador dentro de cada fold.
- `GridSearchCV` evalúa las 12 combinaciones de cada espacio; `RandomizedSearchCV` evalúa 6 del mismo espacio (`n_iter=6`, `random_state=42`).
- Ambas búsquedas usan `n_jobs=1`, `error_score="raise"`, `return_train_score=True`, macro-F1 y accuracy como métricas y `refit="fi_macro"`.
- Se elige la configuración por macro-F1 medio de CV y se reajusta con todo TRAIN. Se finalizan las búsquedas antes de evaluar TEST; este no se utiliza para seleccionar hiperparámetros. 


## Ensambles

| Modelo | Espacio de Búsqueda | Parámetros FIjos |
| --- | --- | --- |
| Random Forest | `n_estimators`: 100, 200; `max_depth`: 10, 20, None; `min_samples_leaf`: 1,2 | `bootstrap=True`, `max_features="sqrt"`, `random_state=42`, `n_jobs=1` |
| AdaBoost |  `n_estimators`: 100, 200; `learning_rate`: 0.05, 0.1, 1.0; `estimator__max_depth`: 1, 2 | Árbol de decisión como estimador base; `random_state=42` en ambos |
| Gradient  | `n_estimators`: 50, 100; `learning_rate`: 0.05, 0.1; `max_depth`: 1, 2, 3 | `loss="log_loss"`, `subsample=1.0`, `random_state=42` |

Cada embedding se evalúa con los tres ensambles y las dos búsquedas: 18 búsquedas por base, 36 en total. Cada base requiere 486 ajustes de CV y 18 reajustes finales.

## Resultados
Se conservarán los `cv_results` completos, matrices de confusión, errores por identidad, índices de las particiones y folds, semillas, versiones de software y características del equipo. Los pipelines entrenados se guardarán en `data/modelos/`, los CSV en `data/resultados/` y las figuras en `figuras/`.

## Interfaz

`streamlit run app.py` permitirá elegir Olivetti o LFW, PCA, LDA o Fisherfaces, el ensamble y una fotografía del conjunto de prueba. La pantalla mostrará la foto, la identidad real, la identidad predicha, el acierto o error y las probabilidades por clase. El pipeline se carga ya entrenado, no se reajusta al predecir.

No cargue fotografías personales. Los rostros son datos biométricos.

## Diseño en breve

`PipelineExperimentos` coordina:

1. `CargadorOlivetti` o `CargadorLFW`.
2. `DivisorEstratificado`, con los mismos índices de partición y CV para todas las búsquedas de una base.
3. `FabricaExtractores` y `FabricaClasificadores`, que constuyen el pipeline sin ajustar.
4. `GridSearchCV` y `RandomizedSearchCV`, que seleccionan y reajustan el mejor pipeline según macro-F1.
5. `Evaluador` y `Visualizador`, que registran las métricas, tiempos y figuras sin volver a ajustar los modelos.
6. `ServicioReconocimiento`, que lee el pipeline entrenado y clasifica las fotos de prueba.

## Ética

- El análisis es académico y no justifica vigilancia ni un rendimiento en poblaciones nuevas.
- Use Olivetti y LFW respetando sus condiciones y cite las fuentes.
- No incorpore fotografías personales sin autorización ni infiera atributos sensibles.
- Un acierto en este conjunto de prueba no demuestra que el sistema reconozca a otras personas.

## Estructura del repositorio

```
main.py                 Experimentos, tabla y figuras
app.py                  Interfaz Streamlit
environment.yml         Entorno conda
src/pipeline.py         PipelineExperimentos
src/datos/              Olivetti y LFW
src/embeddings/         PCA, LDA y Fisherfaces
src/clasificadores/     Ensambles (pendientes)
src/evaluacion/         Métricas y figuras
src/interfaz/           Predicción sobre el conjunto de prueba
data/                   Caché, modelos y CSV (generados)
figuras/                Comparaciones y confusiones
```
