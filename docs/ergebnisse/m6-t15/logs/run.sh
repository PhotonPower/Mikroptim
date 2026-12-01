#!/bin/bash
# $1 = name, $2 = start, $3 = budget
cd /c/Users/frenn/Documents/Mikroptim/.claude/worktrees/agent-a7f7a02a6dec5ede6
OPT="--farb-stetig --farb-ziel voll --farb-modul doublet --farb-chromatisch 0.5 --feldregel --einfuegen-verbessern 4 --rueckbau-punkt 0.85"
python -u tools/m6t6_zielspezifikation.py --gpu --exe C:/mko/t15/bin/mikroptim.exe --zyklus apertur,feld --zyklus-runden 4 --start "$2" --elementbudget "$3" --farb-budget 6 $OPT --out docs/ergebnisse/m6-t15/$1 > /c/mko/t15/run_$1.log 2>&1
echo "exit $?" >> /c/mko/t15/run_$1.log
