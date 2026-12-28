from astropy.io import fits

file_path = r"D:\ASTRA-AI\02_Dataset\tess2021232031932-s0042-0000000404713783-0213-s_lc.fits"

with fits.open(file_path) as hdul:
    for key in ["TIMESYS", "BJDREFI", "BJDREFF"]:
        print(key, hdul[1].header.get(key))