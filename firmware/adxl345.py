from machine import I2C, Pin
import time, struct

class ADXL345:
    ADDR = 0x53

    def __init__(self, i2c_scl=6, i2c_sda=5, freq=400000):
        self.i2c = I2C(0, scl=Pin(i2c_scl), sda=Pin(i2c_sda), freq=freq)


        while self.ADDR not in self.i2c.scan():
            print("ADXL345 not detected on I2C bus")
            time.sleep_ms(100)

        # POWER_CTL → Measure mode
        self._write(0x2D, 0x08)

        # DATA_FORMAT → Full resolution, ±2g
        self._write(0x31, 0x08)

        # BW_RATE → 100 Hz
        self._write(0x2C, 0x0A)

        time.sleep_ms(10)

    def _write(self, reg, val):
        try:
            self.i2c.writeto_mem(self.ADDR, reg, bytes([val]))
        except Exception as e:
            print(f"Write Exception: {e}")

    def _read(self, reg, nbytes):
        res = None
        try:
            res = self.i2c.readfrom_mem(self.ADDR, reg, nbytes)
        except Exception as e:
            print(f"Read Exception: {e}")
        finally:
            return res

    def read_raw(self):
        data = self._read(0x32, 6)
        x = 0.0
        y = 0.0
        z = 0.0

        try:
            x, y, z = struct.unpack("<hhh", data)
        except Exception as e:
            print(f"Unpack Exception: {e}")
        finally:
            return x, y, z

