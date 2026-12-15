# Proyecto Analisis Numérico
Este GitHub contiene la implementación en Julia de un modelo de difusión 1D basado en una WaveNet reducida, evaluado bajo distintas precisiones de punto flotante, a saber, **8, 16, 32 y 64 bits** para analizar el impacto del redondeo unitario y la propagación de errores sobre la reconstrucción de una señal sinusoidal pura de $440\text{ Hz}$.

Para la reproducción de audios e ilustración de las imágenes revisar el siguiente enlace: https://crreyes-unal.github.io/ProyectoAnalisisNumerico/

**Estructura:**

- El archivo Proyecto_Analisis_numerico.pdf contiene el documento tipo artículo del proyecto.
- La carpeta precisiones contiene los códigos de la red WaveNet reducida con las distintas precisiones. La de 32 bits es el modelo general con lo cual se dejo en formato Markdown de Git.
- La carpeta de audios contiene los audios de las muestras generadas por cada una de las precisiones.
