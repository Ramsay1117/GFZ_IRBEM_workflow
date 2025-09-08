class MagFields:
    def __init__(self, kext="T96", options=None, sysaxes="SM", verbose=False):
        self.kext = kext
        self.options = options or [0, 0, 0, 0, 0]
        self.sysaxes = sysaxes
        self.verbose = verbose
        print("✅ IRBEM MagFields initialized with:", kext, options, sysaxes, verbose)

    from IRBEM import Coords  # Ensure Coords is available

    def convert_coords(self, points, sysin, sysout, utc):
        transformer = self.Coords(verbose=self.verbose)
        return transformer.transform(utc, points, sysin, sysout)
