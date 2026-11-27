### Requisitos previos y guía de replicación

Este repositorio contiene la implementación en **Julia** de un modelo de difusión 1D basado en `WaveNetMini` (`Flux.jl`), evaluado bajo distintas precisiones de punto flotante (**8, 16 y 32 bits**) para analizar el impacto del redondeo unitario y la propagación de errores sobre la reconstrucción de una señal sinusoidal pura de $440\text{ Hz}$.

### 1. Librerías necesarias

Antes de ejecutar cualquiera de las arquitecturas, instala los paquetes requeridos desde la consola de Julia (REPL):

```julia
using Pkg
Pkg.add(["Flux", "CUDA", "Optimisers", "Plots", "FFTW"])
```

*(Los módulos `Statistics` y `Printf` forman parte de la biblioteca estándar de Julia y no requieren instalación adicional).*

### 2. Inicialización del entorno (común a todas las arquitecturas)

Para evitar repetir las importaciones en cada archivo, ejecuta primero el siguiente bloque al iniciar tu sesión de Julia o cuaderno (Jupyter / Pluto). Este carga todas las dependencias y detecta automáticamente si hay una GPU compatible con CUDA disponible:

```julia
using Flux
using CUDA
using Statistics
using Printf
using Optimisers
using Plots
using FFTW

device = CUDA.functional() ? gpu : cpu
println("Dispositivo activo: ", CUDA.functional() ? "CUDA (GPU)" : "CPU")
```

### 3. Estructura de la carpeta

* **`01_requisitos_y_guia.md`:** Librerías, configuración de hardware e instrucciones de replicación (este archivo).
* **`02_base_invariante.md`:** Descripción de los hiperparámetros, señal sintética ($440\text{ Hz}$, $f_s = 16000\text{ Hz}$, $L = 2048$), topología base de `WaveNetMini` y esquema de entrenamiento compartidos por todos los experimentos.
* **`03_wavenet_8bits.md`:** Implementación en punto flotante de **8 bits (FP8 E4M3)** con operador de redondeo explícito `fl_8bits`, cuantización post-entrenamiento, inferencia estricta en 8 bits y análisis FFT.
* **`04_wavenet_16bits.md`:** Implementación en media precisión de **16 bits (`Float16`)** con pesos maestros en `Float32`, conversión estricta mediante `Flux.f16`, difusión inversa protegida contra absorción y análisis FFT.
* **`05_wavenet_32bits.md`:** Implementación de referencia en precisión simple de **32 bits (`Float32`)**, entrenada y evaluada de forma nativa.

### 4. Orden para replicar los experimentos

Para reproducir los resultados de cualquier arquitectura de manera limpia y reproducible, sigue este orden:

1. **Cargar librerías y dispositivo:** Ejecuta el bloque de la **Sección 2** de este archivo una sola vez al abrir la sesión de Julia.
2. **Revisar la configuración común (opcional):** Consulta `02_base_invariante.md` para verificar las constantes físicas, los hiperparámetros y la arquitectura compartida entre experimentos.
3. **Elegir una arquitectura:** Abre únicamente el archivo correspondiente a la precisión que deseas evaluar (`03_wavenet_8bits.md`, `04_wavenet_16bits.md` o `05_wavenet_32bits.md`).
4. **Ejecutar el flujo completo de esa arquitectura en orden secuencial:**
   * Definición de datos, calendario de ruido ($\beta$, $\alpha$, $\bar{\alpha}$) y operadores propios de la precisión.
   * Construcción de la red `WaveNetMini` adaptada a la arquitectura.
   * Entrenamiento del modelo (8000 pasos) y cuantización/conversión final cuando aplique (8 y 16 bits).
   * Evaluación del error cuadrático medio (MSE) por paso temporal $t$ frente a la predicción trivial.
   * Generación inversa de las señales de audio y análisis espectral mediante la Transformada Rápida de Fourier (FFT).
5. **Limpiar la sesión entre arquitecturas:** Si vas a ejecutar otra arquitectura en el mismo cuaderno, reinicia el kernel (`Kernel > Restart` en Jupyter) y vuelve al **Paso 1** para liberar memoria de la GPU y evitar conflictos de nombres en el entorno.
