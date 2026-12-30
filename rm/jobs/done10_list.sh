for m in 2 3 4 5 6 7; do
 for q in ab abc abcda abcdab; do echo "task=abcd map=$m mode=rm ent=0.173 it=200 seq=$q seed=3 nsh=1"; done
 for q in ab abc abcda abcdab; do for s in 2 3; do echo "task=abcd map=$m mode=rm ent=0.173 it=200 seq=$q seed=$s nsh=0"; done; done
done
