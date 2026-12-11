import os

from pyearthmesh.utility.conversion.convert_vector_to_domain_file import (
    convert_vector_to_domain_file,
)

sWorkspace_data = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data")
)
sWorkspace_landocean = os.path.join(
    sWorkspace_data, "healpix", "10km", "Parquet", "02", "landoceanmask"
)

sFilename_vector_in = os.path.join(sWorkspace_landocean, "merged_land_cells.parquet")
sFilename_netcdf_out = os.path.join(
    sWorkspace_landocean, "land_domain_file_healpix_10km.nc"
)
sFilename_scripgrid_out = os.path.join(
    sWorkspace_landocean, "scrip_grid_healpix_10km.nc"
)

convert_vector_to_domain_file(
    sFilename_vector_in,
    sFilename_netcdf_out,
    sFilename_scripgrid_out=sFilename_scripgrid_out,
)
