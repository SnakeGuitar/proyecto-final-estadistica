# Proyecto Final: Estimacion de Esfuerzo de Software

Este repositorio contiene la ejecucion del proyecto final con dos datasets NESMA:

- `recursos/45.csv`
- `recursos/429.csv`

La variable independiente es `FSM` y la variable dependiente es `Effort`.

## Ejecucion

Desde la raiz del proyecto:

```powershell
python scripts/analisis_estadistico.py
```

El script genera automaticamente estadisticos descriptivos, graficos, modelos de regresion lineal, pruebas de normalidad, comparacion de rendimiento y un reporte preliminar.

## Entregables Generados

- `resultados/reporte_final.pdf`: reporte preliminar en PDF.
- `resultados/reporte_final.md`: version editable en Markdown.
- `resultados/tablas/estadisticos_descriptivos.csv`
- `resultados/tablas/regresion_lineal.csv`
- `resultados/tablas/pruebas_normalidad.csv`
- `resultados/tablas/comparacion_modelos.csv`
- `resultados/graficos/`: histogramas, boxplots, dispersion, residuos y Q-Q plots.

## Resultados Clave

| Dataset | Ecuacion | Correlacion r | R2 | RMSE | MAE |
|---|---|---:|---:|---:|---:|
| 45 | `Effort = 13.9527 + 0.5959(FSM)` | 0.929928 | 0.864767 | 194.5937 | 154.1020 |
| 429 | `Effort = 415.1543 + 2.4755(FSM)` | 0.899422 | 0.808959 | 902.6773 | 695.7258 |

Los residuos del dataset `45` son compatibles con normalidad en las dos pruebas aplicadas. Los residuos del dataset `429` rechazan normalidad, por lo que la comparacion de rendimiento usa una alternativa no parametrica para dos muestras independientes.

El reporte final incluye la interpretacion de las fases I, II y III: distribucion de datos, presencia de valores extremos, lectura de las ecuaciones de regresion, comportamiento de los residuos, pruebas de normalidad y justificacion de la prueba Mann-Whitney U para comparar el rendimiento.

## Fase IV: Analisis Critico e Interpretacion

### 4.1 Tendencia general del modelo

En los dos datasets se nota una relacion positiva entre `FSM` y `Effort`: cuando aumenta el tamano funcional del software, tambien tiende a aumentar el esfuerzo. Esto tiene sentido dentro del contexto de estimacion de esfuerzo, porque un sistema mas grande normalmente requiere mas horas de desarrollo.

El dataset `45` dio un ajuste mas alto (`R2 = 0.8648`) y una correlacion fuerte (`r = 0.9299`). A simple vista, este conjunto parece mas ordenado y la regresion lineal se adapta mejor a los datos. Tambien puede influir que sea una muestra mas pequena, porque con menos observaciones es mas facil que el conjunto se vea mas uniforme.

En el dataset `429`, el ajuste baja un poco (`R2 = 0.8090`), pero sigue siendo bueno. Esta disminucion no significa que el modelo sea malo, sino que al tener mas datos se refleja mejor la variabilidad real de los proyectos. Es decir, el conjunto grande parece estar mas estabilizado y muestra casos mas diversos, por lo que la linea de regresion ya no queda tan pegada a todos los puntos.

### 4.2 Sobreestimacion y subestimacion del esfuerzo

| Dataset | Casos de sobreestimacion | Casos de subestimacion | Condiciones observadas |
|---|---:|---:|---|
| 45 | 22 | 23 | Errores casi balanceados alrededor de cero |
| 429 | 242 | 187 | Mayor tendencia a sobreestimar el esfuerzo |

**Interpretacion**

En el dataset `45`, el modelo esta bastante equilibrado: sobreestima en 22 casos y subestima en 23. Esto indica que no hay una tendencia clara a fallar siempre hacia el mismo lado.

En el dataset `429`, el modelo sobreestima mas veces de las que subestima. Esto puede pasar porque la regresion lineal intenta resumir muchos proyectos distintos con una sola linea. Al haber mas variacion, algunos proyectos reales quedan por debajo de lo que el modelo espera.

### 4.3 Patrones sistematicos en los errores

| Aspecto evaluado | Dataset 45 | Dataset 429 |
|---|---|---|
| Linealidad | Adecuada | Adecuada, aunque con mas dispersion |
| Homocedasticidad | Mas estable | Posible variacion en los errores |
| Normalidad de residuos | Compatible con normalidad | No compatible con normalidad |
| Presencia de valores atipicos | Menor presencia | Mayor presencia probable |

**Interpretacion**

Los residuos del dataset `45` se comportan de forma mas estable y las pruebas de normalidad no rechazan la hipotesis nula. En cambio, en el dataset `429` las pruebas si rechazan normalidad. Esto refuerza la idea de que el conjunto grande contiene mas variacion y posiblemente algunos valores extremos o patrones que una regresion lineal simple no alcanza a explicar por completo.

### 4.4 Relacion entre complejidad del modelo y ganancia predictiva

La regresion lineal simple funciona bien como primer modelo porque es facil de interpretar y logra explicar una parte importante del esfuerzo en ambos datasets. Sin embargo, el dataset `429` muestra que el esfuerzo no depende solo del tamano funcional. Tambien podrian influir otros factores como experiencia del equipo, tecnologia, complejidad del sistema o forma de trabajo.

Por eso, para el dataset grande podria valer la pena probar modelos mas complejos, siempre comparando si la mejora realmente justifica perder simplicidad. La regresion lineal sigue siendo util como modelo base, pero no necesariamente captura toda la realidad del esfuerzo de desarrollo.

### 4.5 Sintesis de la Fase IV

En resumen, el tamano funcional NESMA si es un buen predictor del esfuerzo, pero no explica todo por si solo. El dataset `45` muestra un ajuste mas alto y residuos mas estables, mientras que el dataset `429`, al ser mas grande y diverso, presenta un comportamiento mas realista y con mas dispersion. Por eso el modelo lineal sigue siendo valido como referencia, aunque en conjuntos mas grandes puede ser necesario considerar otros factores o modelos adicionales.

## Fase V: Conclusiones

A partir del analisis realizado, se puede concluir que el tamano funcional NESMA (`FSM`) tiene una relacion clara y positiva con el esfuerzo de desarrollo (`Effort`). En ambos datasets, la correlacion fue alta y los modelos de regresion lineal lograron explicar una parte importante de la variabilidad del esfuerzo, lo que confirma que `FSM` es una variable util para realizar estimaciones iniciales.

El dataset `45` presento el mejor ajuste relativo, con un `R2 = 0.8648` y residuos compatibles con normalidad. Esto indica que, para ese conjunto, la regresion lineal simple representa adecuadamente la relacion entre tamano funcional y esfuerzo. Ademas, los casos de sobreestimacion y subestimacion quedaron practicamente equilibrados, por lo que no se observo un sesgo fuerte del modelo hacia un lado.

El dataset `429` tambien mostro una relacion lineal fuerte, aunque con un ajuste menor (`R2 = 0.8090`) y errores mas grandes. Este comportamiento parece deberse a que el conjunto grande contiene mas variabilidad real entre proyectos. Al incluir mas observaciones, aparecen casos mas diversos y posibles valores atipicos, lo cual hace que la regresion lineal siga siendo util, pero menos precisa que en el conjunto pequeno.

Las pruebas de normalidad reforzaron esta diferencia entre datasets. Mientras que los residuos del dataset `45` fueron compatibles con normalidad, los del dataset `429` no lo fueron. Por esa razon, la comparacion del rendimiento se realizo mediante una prueba no parametrica. El resultado indico diferencias estadisticamente significativas entre los errores de ambos modelos.

En general, la regresion lineal simple funciona como un buen modelo base para estimar esfuerzo a partir de NESMA, especialmente por su facilidad de interpretacion. Sin embargo, los resultados tambien muestran que el esfuerzo de desarrollo no depende unicamente del tamano funcional. En datasets mas grandes y variados, seria conveniente considerar variables adicionales o modelos mas flexibles para capturar mejor la complejidad real de los proyectos de software.
