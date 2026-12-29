# NOEMA · P vs NP en Lean 4

Laboratorio experimental de la arquitectura de Kaoru Aguilera Katayama. Dos preguntas guían el trabajo. ¿Qué aprende un agente desde cero al actuar sobre un entorno? ¿Qué argumentos sobre clases de complejidad consigue construir y verificar en Lean?

**P vs NP sigue abierto.** El repositorio distingue los resultados que comprueba Lean, los intentos de búsqueda y las mediciones de la simulación. Ninguno de ellos certifica inteligencia general.

## Comprobar las primeras formalizaciones

Con [Lean y Lake](https://lean-lang.org/install/) en el PATH, desde la raíz del repositorio:

```sh
lake build
lake env lean -DwarningAsError=true Checks/Kernel.lean
```

La versión está fijada en `lean-toolchain`. Sólo se usa la biblioteca estándar.

- [Máquinas](Complexity/Machine.lean) define programas finitos de pilas binarias con una instrucción por paso. La entrada y el testigo ocupan pilas separadas. Un *timeout* no equivale a rechazo.
- [Clases](Complexity/Basic.lean) demuestra la inclusión P ⊆ NP, también relativa a cualquier oráculo. Reduce la separación a exhibir un lenguaje de NP fuera de P.
- [Registro](docs/PROGRESO.md) identifica los resultados parciales y las obligaciones pendientes.

Los commits en esta rama conservan las etapas reproducibles del trabajo.
