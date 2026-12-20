mpirun -np 8 rangular_mpi <<EOF
y
EOF
rwfnestimate <<EOF
y
1
rwfn.prim.inp
*
EOF
mpirun -np 8 rmcdhf_mpi <<EOF
y
1
1
5


100
EOF
