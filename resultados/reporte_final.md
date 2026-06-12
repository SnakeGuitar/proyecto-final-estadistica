# Proyecto Final: Estimacion de Esfuerzo de Software

**Nombre:** Luis Donaldo Ortiz García

**Asignatura:** Estadística para la Calidad de Software

**Fecha:** 12 de junio de 2026

## Introduccion

Este reporte presenta el analisis exploratorio, modelado predictivo y evaluacion estadistica de dos conjuntos de datos NESMA. La variable independiente es el tamano funcional medido en puntos de funcion NESMA (FSM) y la variable dependiente es el esfuerzo de desarrollo medido en horas-hombre.

## Fase I: Analisis Exploratorio de Datos

### Tabla 1: Estadisticos descriptivos

| Dataset | Variable | N | Media | Mediana | Desv. est. | Min | Q1 | Q3 | Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 45 | Tamano funcional NESMA (FSM) | 45 | 1339.6667 | 1232.0 | 835.1254 | 110.0 | 690.0 | 1800.0 | 3558.0 |
| 45 | Esfuerzo (horas-hombre) | 45 | 812.2444 | 703.0 | 535.1396 | 78.0 | 429.0 | 1191.0 | 2141.0 |
| 429 | Tamano funcional NESMA (FSM) | 429 | 977.2191 | 794.0 | 751.2368 | 5.0 | 408.0 | 1366.0 | 3724.0 |
| 429 | Esfuerzo (horas-hombre) | 429 | 2834.2587 | 2408.0 | 2067.6462 | 8.0 | 1200.0 | 4019.0 | 10151.0 |

Para cada conjunto de datos se generaron histogramas, diagramas de caja y graficos de dispersion con linea de tendencia. Las figuras se encuentran en la carpeta `resultados/graficos`.

En el dataset `45`, los valores de `FSM` y `Effort` muestran una relacion positiva fuerte. La dispersion de los puntos es relativamente ordenada y la linea de tendencia representa bien el comportamiento general. Los boxplots permiten observar que existen valores altos, pero estos no rompen de forma grave el patron lineal.

En el dataset `429`, tambien existe una relacion positiva clara entre tamano funcional y esfuerzo, aunque la dispersion es mayor. Esto es esperable porque el conjunto contiene muchas mas observaciones y, por lo tanto, refleja una variedad mas amplia de proyectos. En este caso, los histogramas y boxplots sugieren mayor variabilidad y presencia de casos extremos, especialmente en el esfuerzo.

En conjunto, el analisis exploratorio confirma que `FSM` es una variable relevante para explicar `Effort`, pero tambien muestra que la relacion no es perfectamente uniforme en todos los proyectos.

## Fase II: Modelado mediante Regresion Lineal

### Tabla 2: Resultados de regresion lineal simple

| Dataset | Ecuacion | Correlacion r | R2 | RMSE | MAE | MAPE (%) |
| --- | --- | --- | --- | --- | --- | --- |
| 45 | Effort = 13.9527 + 0.5959(FSM) | 0.929928 | 0.864767 | 194.5937 | 154.102 | 23.4659 |
| 429 | Effort = 415.1543 + 2.4755(FSM) | 0.899422 | 0.808959 | 902.6773 | 695.7258 | 84.7816 |

El modelo estimado para cada dataset sigue la forma: `Esfuerzo = beta0 + beta1(FSM)`. Tambien se generaron graficos de residuos, histogramas de residuos y graficos Q-Q para revisar patrones, heterocedasticidad y normalidad.

Para el dataset `45`, la ecuacion estimada fue `Effort = 13.9527 + 0.5959(FSM)`. Esto significa que, por cada punto adicional de `FSM`, el esfuerzo estimado aumenta aproximadamente 0.596 horas-hombre. El `R2 = 0.8648` indica que el modelo explica cerca del 86.48% de la variabilidad del esfuerzo, por lo que el ajuste es alto.

Para el dataset `429`, la ecuacion estimada fue `Effort = 415.1543 + 2.4755(FSM)`. En este caso, cada punto adicional de `FSM` se asocia con un aumento aproximado de 2.476 horas-hombre. El `R2 = 0.8090` tambien representa un buen ajuste, aunque menor que en el dataset `45`.

Los graficos de residuos ayudan a distinguir si el error del modelo se comporta de forma aleatoria o si presenta patrones. En el dataset `45`, los residuos se ven mas equilibrados alrededor de cero. En el dataset `429`, los errores son mas amplios, lo cual sugiere que el modelo lineal captura la tendencia general, pero no toda la variabilidad del esfuerzo.

## Fase III: Evaluacion Estadistica de Modelos

### Tabla 3: Pruebas de normalidad sobre residuales

| Dataset | Prueba | H0 | H1 | Estadistico | p-valor | Decision | Interpretacion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 45 | Jarque-Bera | Los residuales siguen una distribucion normal | Los residuales no siguen una distribucion normal | 1.370586 | 0.503943 | No rechazar H0 | Compatible con normalidad |
| 45 | Kolmogorov-Smirnov aprox. | Los residuales estandarizados siguen una distribucion normal | Los residuales estandarizados no siguen una distribucion normal | 0.099178 | 0.74612 | No rechazar H0 | Compatible con normalidad |
| 429 | Jarque-Bera | Los residuales siguen una distribucion normal | Los residuales no siguen una distribucion normal | 11.412389 | 0.003325 | Rechazar H0 | Evidencia contra normalidad |
| 429 | Kolmogorov-Smirnov aprox. | Los residuales estandarizados siguen una distribucion normal | Los residuales estandarizados no siguen una distribucion normal | 0.079369 | 0.008418 | Rechazar H0 | Evidencia contra normalidad |

### Tabla 4: Comparacion del rendimiento

| Prueba | Variable comparada | Estadistico | p-valor | Decision | Nota | Criterio de seleccion |
| --- | --- | --- | --- | --- | --- | --- |
| Mann-Whitney U | Errores absolutos de prediccion | 2757.0 | <0.000001 | Rechazar H0 | Alternativa no parametrica para dos muestras independientes; Friedman requiere diseno pareado. | Normalidad no aceptada en al menos una prueba |

La decision entre una prueba parametrica y una no parametrica se realizo con base en los resultados de normalidad. Cuando la normalidad no se sostiene para ambos modelos, se usa una alternativa no parametrica adecuada al diseno de dos muestras independientes.

En el dataset `45`, las dos pruebas de normalidad no rechazaron la hipotesis nula, por lo que sus residuos pueden considerarse compatibles con una distribucion normal al nivel de significancia de 0.05. Esto respalda que el modelo lineal tiene un comportamiento estadistico razonable para este conjunto.

En el dataset `429`, tanto Jarque-Bera como Kolmogorov-Smirnov rechazaron la normalidad de los residuos. Esto indica que los errores no se distribuyen de forma normal y que probablemente existen valores extremos, asimetria o patrones no capturados por una regresion lineal simple.

Debido a que no se cumple normalidad en ambos modelos, no se uso ANOVA como comparacion principal. Tampoco se aplico Friedman porque esa prueba requiere un diseno pareado. En su lugar, se utilizo Mann-Whitney U como alternativa no parametrica para comparar los errores absolutos de dos muestras independientes. El p-valor menor a 0.000001 indica que existen diferencias estadisticamente significativas entre el rendimiento de ambos modelos.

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
