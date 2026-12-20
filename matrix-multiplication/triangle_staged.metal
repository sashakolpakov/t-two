// Appended to triangle_sections.metal for the matched comparison.
// A stronger staged version. Only expand the 3P mixed directions, read
// each pure direction from the original buffer in the multiplication pass.
kernel void differences(device const Pair *a, device const Pair *b, constant ushort4 *dirs,
                        device Pair *x, device Pair *y, uint gid [[thread_position_in_grid]]) {
    Tile u,v;
    forms(a,b,dirs,gid+gid/(3*P)*P,u,v);
    write4(x,gid,u);
    write4(y,gid,v);
}

kernel void from_sums(device const Pair *a, device const Pair *b,
                      device const Pair *x, device const Pair *y, device Pair *z,
                      uint gid [[thread_position_in_grid]]) {
    uint s=gid/(4*P);
    Tile u,v;
    if (gid%(4*P)<3*P) {
        uint idx=gid-s*P;
        u=read4(x,idx); v=read4(y,idx);
    } else {
        uint idx=s*N+gid%P;
        u=read4(a,idx); v=read4(b,idx);
    }
    write4(z,gid,product4(u,v));
}
