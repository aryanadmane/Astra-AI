import lightkurve as lk

tic_id = 404713783

# Search MAST for TESS light curves
search_result = lk.search_lightcurve(
    f"TIC {tic_id}",
    mission="TESS"
)

# Display available observations
print(search_result)

# Download all available matching light curves
if len(search_result) > 0:
    downloaded = search_result.download_all(
        download_dir="05_Lightcurve_Analysis/TESS_Data"
    )

    print("Downloaded observations:")
    print(downloaded)
else:
    print("No matching light-curve products found.")