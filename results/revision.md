# Analyses de révision (profil full)

## M1 - Qualité du portefeuille face aux résultats publiés (instances de Schneider)
- ALNS-FR vs full (BKS) : écart moyen +4.58 %, médian +5.92 %, meilleure graine +2.93 %, +1.87 véhicule(s) en moyenne (56 instances).
- ALNS-PR vs partial : écart moyen +2.55 %, médian +3.63 %, meilleure graine +0.88 %, +1.43 véhicule(s) en moyenne (55 instances).
- SISR-FR vs full (BKS) : écart moyen +2.92 %, médian +4.64 %, meilleure graine +1.90 %, +1.92 véhicule(s) en moyenne (56 instances).
- SISR-PR vs partial : écart moyen +0.78 %, médian +2.06 %, meilleure graine +0.07 %, +1.43 véhicule(s) en moyenne (55 instances).
- ILS-PR vs partial : écart moyen +2.03 %, médian +3.15 %, meilleure graine +0.96 %, +1.83 véhicule(s) en moyenne (55 instances).
Attention : la référence minimise d'abord le nombre de véhicules ; avec plus de véhicules, nos distances peuvent être plus courtes, surtout dans les classes à horizon long (R2, RC2).

## M2 - La recharge complète est-elle réellement infaisable ?
- Instances où un algorithme FR n'a trouvé aucune solution faisable (au moins une graine) : 50/416 (autonomy_depot médian 0.46 contre 0.72).
- Instances PROUVÉES infaisables en recharge complète (un client ne peut être servi par aucune tournée) : 40/416 ; parmi les échecs des heuristiques : 40 prouvés, 10 non prouvés.
- Sans les instances où FR échoue (366 instances) : gain médian de la recharge partielle 3.06 %, gain moyen 3.92 % (la moyenne n'est plus gonflée par les écarts de 100 %).

## M2 (suite) - Placement exact des stations (décodeur version 2, script 11)
- Échecs FR non prouvés : 10 instances ; avec le placement exact, SISR-FR est faisable sur toutes les graines pour 10 d'entre elles ; gain médian de la recharge partielle sur ces instances : 5.83 %.
- H3' avec les gains corrigés de ces instances : gain médian 5.18 % dans R** contre 0.45 % ailleurs, A12 = 0.87.
- Échantillon de 15 autres instances : variation médiane du coût de SISR-FR -0.87 % (max. en valeur absolue 3.64 %, Wilcoxon p = 0.303) ; gain médian de la recharge partielle 3.84 % (décodeur glouton) contre 2.99 % (placement exact).

## M3 - H3' se réduit-elle au nombre de recharges ?
- Recharges par tournée (solutions FR), médiane : 0.72 dans R**, 0.19 ailleurs.
- Instances avec au moins 0.5 recharge(s) par tournée en FR (n=187) : gain médian 4.64 % dans R** (151) contre 0.51 % ailleurs (36), p = <0.001, A12 = 0.87 (large).
- Instances avec au moins 1.0 recharge(s) par tournée en FR (n=73) : gain médian 4.95 % dans R** (52) contre 0.45 % ailleurs (21), p = <0.001, A12 = 0.86 (large).
- Régression sur les rangs du gain : recharges par tournée t = 0.56 (p = 0.574), couplage temps-énergie t = 11.31 (p = <0.001), tension batterie t = 2.82 (p = 0.005).
- Gain par recharge vs couplage temps-énergie : Spearman = 0.55 (p = <0.001).

## m2 - Recharge linéaire ou non linéaire
- Gain médian : 3.26 % (non linéaire, n=189) contre 2.56 % (linéaire, n=121) ; Mann-Whitney bilatéral p = 0.228.

## M4 - Sensibilité de H1 aux plages du générateur
- Référence = all generated instances (as in H1) (n=300) : aire moyenne 0.274 contre 0.136 pour le benchmark, p = 0.002.
- Référence = battery range of the benchmark (n=191) : aire moyenne 0.247 contre 0.136 pour le benchmark, p = 0.002.
- Référence = linear charging only (n=120) : aire moyenne 0.298 contre 0.136 pour le benchmark, p = 0.002.
- Référence = both restrictions (n=69) : aire moyenne 0.248 contre 0.136 pour le benchmark, p = 0.002.

## m1 - Empreinte de la décision « la recharge partielle apporte un gain matériel »
- Gain matériel (> 1.0 %) sur 68.7 % des instances ; empreinte : aire 22.5 % de l'espace, pureté 0.85.
- Gain négligeable : empreinte d'aire 3.0 %, pureté 0.98.

## m8 - Intégrale primale et temps jusqu'à la meilleure solution
- ALNS-FR : intégrale primale 0.208, temps jusqu'à la meilleure solution 74.8 s.
- ALNS-PR : intégrale primale 0.056, temps jusqu'à la meilleure solution 89.5 s.
- SISR-FR : intégrale primale 0.189, temps jusqu'à la meilleure solution 85.7 s.
- SISR-PR : intégrale primale 0.042, temps jusqu'à la meilleure solution 95.3 s.
- ILS-PR : intégrale primale 0.059, temps jusqu'à la meilleure solution 57.3 s.

## m6 - Calibrage de l'unité de travail (temps CPU par million d'unités)
- Exécutions arrêtées par la limite de temps CPU avant la fin du budget : 0.2 %.
- ALNS-FR : 46.0 s par million d'unités (médiane).
- ALNS-PR : 56.6 s par million d'unités (médiane).
- SISR-FR : 51.5 s par million d'unités (médiane).
- SISR-PR : 56.8 s par million d'unités (médiane).
- ILS-PR : 46.5 s par million d'unités (médiane).
- Écart entre l'algorithme le plus lent et le plus rapide : 24 %.

## R1 - Gain de la recharge partielle à temps CPU égal
- SISR-PR évalué à 91 % de son budget (temps CPU de SISR-FR) : gain médian 3.58 % contre 3.60 % à budget complet.
- H3' à temps CPU égal : 5.25 % dans R** contre 0.39 % ailleurs, A12 = 0.89.
- ALNS-PR évalué à 81 % de son budget (temps CPU de ALNS-FR) : gain médian 3.75 % contre 3.92 % à budget complet.

## m3 - Objectif hiérarchique (véhicules puis distance)
- SISR-FR vs BKS (recharge complète) : +1.22 véhicule, distance +4.34 %.
- SISR-PR vs Keskin & Çatay (recharge partielle) : +0.81 véhicule, distance +1.85 %.
- Gain de la recharge partielle sous objectif hiérarchique : médiane 3.78 % de distance, 0.39 véhicule économisé en moyenne.
