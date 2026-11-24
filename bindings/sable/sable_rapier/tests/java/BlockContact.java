public final class BlockContact {
    public int calls;
    public boolean wrongThread;
    private final Thread owner = Thread.currentThread();

    public double[] onCollision(int x, int y, int z, int otherX, int otherY, int otherZ,
                                double px, double py, double pz, double speed, boolean hasOtherBlock) {
        if (Thread.currentThread() != owner) wrongThread = true;
        if (x == 0 && y == 0 && z == 0 && otherX == 16 && otherY == 0 && otherZ == 0
                && Double.isFinite(px + py + pz + speed) && hasOtherBlock) calls++;
        return new double[] {0.0, 0.0, 0.0, 0.0};
    }
}
