# Registro de investigación

## 01 · Modelo y objetivo

El reloj es `(n+2)^d`, con un exponente fijo por programa. Una pila sólo se puede leer o modificar por la cima. Cada programa menciona un número finito de pilas. Dos pilas permiten representar una cinta con la cabeza entre ambas. Una máquina de varias cintas puede mantener una pila por cinta. Son las simulaciones estándar que motivan la elección del modelo. Esta correspondencia con otras definiciones de máquinas de Turing aún no se ha formalizado aquí.

En NP se cuantifica sobre testigos de longitud estrictamente menor que `(n+2)^k` y se exige terminación para **todos** los testigos admisibles, incluso cuando se rechaza. Con k = 0 sólo se admite la palabra vacía. Esto da la prueba de `p_subset_np`. La clase ordinaria usa el oráculo constantemente falso, equivalente a una rama fija en cada consulta.

`target_iff` precisa qué falta para demostrar P ≠ NP. Encontrar un lenguaje fuera de P por diagonalización dejaría pendiente demostrar su pertenencia a NP. Si se usa un oráculo diferente, la conclusión es relativa a ese oráculo. No se puede sustituir por el vacío sin otra prueba.

Las definiciones y lemas iniciales fueron escritos durante la implementación. El trabajo de búsqueda del agente se identificará por separado.

## Fuente de la arquitectura

Kaoru Aguilera Katayama, *AGI: A Sufficient Architecture for Artificial General Intelligence. NOEMA — The Sufficiency Thesis, Its Construction, and Its Burden of Proof*, 19 de junio de 2026, §§3–9. SHA-256 del manuscrito proporcionado: `faec93407899ab6ef44018d07bb58c7ae8267ac1a83c036e28546de50626fe53`. El manuscrito enuncia una tesis de suficiencia con pruebas empíricas pendientes.
