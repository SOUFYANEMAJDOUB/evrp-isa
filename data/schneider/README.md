# Instances de Schneider, Stenger & Goeke (2014)

Placez ici les 56 instances E-VRPTW à 100 clients et 21 stations :

    c101_21.txt … c109_21.txt, c201_21.txt … c208_21.txt,
    r101_21.txt … r112_21.txt, r201_21.txt … r211_21.txt,
    rc101_21.txt … rc108_21.txt, rc201_21.txt … rc208_21.txt

Source : Schneider M., Stenger A., Goeke D. (2014). The electric vehicle-routing problem with
time windows and recharging stations. Transportation Science 48(4):500–520. Les fichiers sont
diffusés avec l'article et repris dans plusieurs dépôts publics (recherche :
« evrptw instances c101_21 »). Vérifiez que 56 fichiers à 100 clients sont présents.

Format attendu (le lecteur `read_schneider` accepte des espaces variables) :

    StringID   Type  x     y     demand  ReadyTime  DueDate  ServiceTime
    D0         d     40.0  50.0  0.0     0.0        1236.0   0.0
    S0         f     40.0  50.0  0.0     0.0        1236.0   0.0
    ...
    C20        c     10.0  50.0  10.0    0.0        1236.0   90.0

    Q Vehicle fuel tank capacity /77.75/
    C Vehicle load capacity /200.0/
    r fuel consumption rate /1.0/
    g inverse refueling rate /3.39/
    v average Velocity /1.0/
