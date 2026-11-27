### Guía de replicación

Para poder replicar los experimentos realizados y correr los códigos de forma adecuada, es necesario realizar lo siguiente:

### 1. Instalación de paquetes

Se necesita instalar los siguientes paquetes desde la consola de Julia

```julia
using Pkg
Pkg.add(["Flux", "CUDA", "Optimisers", "Plots", "FFTW"])
```

*Nota: En los códigos aparecen `Statistics` y `Printf`, pero estos no requieren instalación adicional ya que forman parte de la biblioteca estándar de Julia*

### 2. Inicialización del entorno 

Para evitar repetir importaciones en cada archivo, en un sólo bloque iniciar los siguientes paquetes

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
*Nota: La linea de código device detecta si hay una GPU compatible con CUDA disponible*

### 3. Orden para replicar los experimentos

Para reproducir los resultados de cualquier arquitectura de manera adecuada, seguir el siguiente orden:

1. Ejecutar el bloque de la **sección 2** de este archivo una sola vez al abrir la sesión de Julia.
2. Elegir una arquitectura. Usar únicamente el código del archivo correspondiente a la precisión que se desea evaluar bien sea de 8, 16 o 32 bits.
3. Ejecutar en orden y de forma completa el flujo de esa arquitectura. El orden es tal cual el que aparece en los códigos. Se pueden correr en bloques distintos siempre que se mantenga el orden.
4. En caso de querer ejecutar otra arquitectura en el mismo cuaderno, reiniciar el kernel (Si es desde un cuaderno Jupyter, dar en Reset Kernel) y realizar desde el paso 1. Esto evita problemas con el entorno.

### Ápendice: Sobre la estructura de la carpeta

* **`01:** Librerías, configuración de hardware e instrucciones de replicación (este archivo).
* **`02`:** Descripción de los hiperparámetros, señal, arquitectura de WaveNetMini y esquema de entrenamiento compartidos por todos los experimentos.
* **`03`:** Implementación en punto flotante de **8 bits**.
* **`04`:** Implementación en precisión media de **16 bits**.
* **`05`:** Implementación de referencia en precisión simple de **32 bits**.


