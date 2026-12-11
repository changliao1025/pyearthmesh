import datetime
import os
import platform
import stat
import subprocess
from pathlib import Path
from shutil import copy2

import numpy as np
from osgeo import gdal, ogr, osr
from pyearth.gis.gdal.gdal_vector_format_support import get_vector_format_from_filename
from pyearth.gis.location.get_geometry_coordinates import get_geometry_coordinates

from pyearthmesh.meshes.structured import dggs
from pyearthmesh.utility.conversion.convert_coordinates import (
    convert_gcs_coordinates_to_meshcell,
)

pDate = datetime.datetime.today()
sDate_default = f"{pDate.year:04d}" + f"{pDate.month:02d}" + f"{pDate.day:02d}"

slash = os.sep

# setup common resolution
aISEA3H = [
    4320.490,
    2539.690,
    1480.02,
    855.419,
    494.959,
    285.6520,
    165.058,
    95.2636,
    55.0226,
    31.7596,
    18.341,
    10.5871,
    6.11367,
    3.52911,
    2.03789,
    1.17638,
    0.67930,
]

aISEA4H = [
    3764.92,
    1913.88,
    961.978,
    481.7710,
    241.0470,
    120.56,
    60.2893,
    30.147,
    15.0741,
    7.53719,
    3.76863,
    1.88432,
    0.94217,
]


def copy_dggrid_binaries_to_output(sWorkspace_output, sFilename_executable_in=None):

    if sFilename_executable_in is not None:
        sFilename_executable = sFilename_executable_in
    else:
        if platform.system() == "Windows":
            sFilename_executable = "dggrid.exe"
        else:
            sFilename_executable = "dggrid"
    # search for system wide binary in the system path
    iFlag_found_binary = 0
    for folder in os.environ["PATH"].split(os.pathsep):
        sFilename_dggrid_bin = os.path.join(folder, sFilename_executable)
        if os.path.isfile(sFilename_dggrid_bin):
            print("Found binary at:", sFilename_dggrid_bin)
            iFlag_found_binary = 1
            break
    else:
        print("Binary not found in system path.")
    if iFlag_found_binary == 1:
        sFilename_new = os.path.join(sWorkspace_output, "dggrid")
        copy2(sFilename_dggrid_bin, sFilename_new)
        os.chmod(sFilename_new, stat.S_IREAD | stat.S_IWRITE | stat.S_IXUSR)
    else:
        print("Binary not found in system path.")
        return


def generate_dggrid_bash_script(sWorkspace_output):
    sName = "dggrid.ini"
    sFilename_configuration = os.path.join(sWorkspace_output, sName)
    os.chdir(sWorkspace_output)
    # determine the system platform
    # Determine the appropriate executable name for the platform
    system = platform.system()
    if platform.system() == "Windows":
        sFilename_executable = "dggrid.exe"
        iFlag_unix = 0
    else:
        sFilename_executable = "./dggrid"

    if system == "Windows":
        # execute binary on Windows
        iFlag_unix = 0
    elif system == "Linux":
        # execute binary on Linux
        iFlag_unix = 1
    elif system == "Darwin":
        # execute binary on macOS
        iFlag_unix = 1
    else:
        # unsupported operating system
        print("Unsupported operating system: " + system)
        print("Please reach out to the developers for assistance.")
        # generate the bash/batch script
    if iFlag_unix == 1:
        sFilename_bash = os.path.join(str(Path(sWorkspace_output)), "run_dggrid.sh")
        ofs = open(sFilename_bash, "w")
        sLine = "#!/bin/bash\n"
        ofs.write(sLine)
        sLine = "cd " + sWorkspace_output + "\n"
        ofs.write(sLine)
        sLine = sFilename_executable + " " + sFilename_configuration + "\n"
        ofs.write(sLine)
        ofs.close()
        os.chmod(sFilename_bash, stat.S_IRWXU)
    else:
        sFilename_bash = os.path.join(str(Path(sWorkspace_output)), "run_dggrid.bat")
        ofs = open(sFilename_bash, "w")
        sLine = "cd " + sWorkspace_output + "\n"
        ofs.write(sLine)
        sLine = sFilename_executable + " " + sFilename_configuration + "\n"
        ofs.write(sLine)
        ofs.close()
        os.chmod(sFilename_bash, stat.S_IRWXU)

    return


def generate_dggrid_slurm_script(
    sWorkspace_output,
    sJob_name="dggrid",
    sPartition="short",
    iNum_nodes=1,
    iNum_tasks_per_node=1,
    iTime_hours=2,
):
    sFilename_slurm = os.path.join(str(Path(sWorkspace_output)), "run_dggrid.job")
    ofs = open(sFilename_slurm, "w")
    sLine = "#!/bin/bash\n"
    ofs.write(sLine)
    sLine = "#SBATCH --job-name=" + sJob_name + "\n"
    ofs.write(sLine)
    sLine = "#SBATCH --partition=" + sPartition + "\n"
    ofs.write(sLine)
    sLine = "#SBATCH --nodes=" + str(iNum_nodes) + "\n"
    ofs.write(sLine)
    sLine = "#SBATCH --ntasks-per-node=" + str(iNum_tasks_per_node) + "\n"
    ofs.write(sLine)
    sLine = "#SBATCH --time=" + f"{iTime_hours:02d}" + ":00:00" + "\n"
    ofs.write(sLine)
    # request all resource on the node
    sLine = "#SBATCH --exclusive" + "\n"
    ofs.write(sLine)
    sLine = (
        "#SBATCH --output="
        + os.path.join(sWorkspace_output, "dggrid_output.log")
        + "\n"
    )
    ofs.write(sLine)
    sLine = (
        "#SBATCH --error=" + os.path.join(sWorkspace_output, "dggrid_error.log") + "\n"
    )
    ofs.write(sLine)
    sLine = "cd " + sWorkspace_output + "\n"
    ofs.write(sLine)
    sLine = "module load gcc/10.2.0" + "\n"
    ofs.write(sLine)
    sLine = "module load python/miniconda2024May29" + "\n"
    ofs.write(sLine)
    sLine = "source /share/apps/python/miniconda4.12.0/etc/profile.d/conda.sh" + "\n"
    ofs.write(sLine)
    sLine = "conda activate dggs" + "\n"
    ofs.write(sLine)
    sLine = "./dggrid dggrid.ini" + "\n"
    ofs.write(sLine)
    ofs.close()
    os.chmod(sFilename_slurm, stat.S_IRWXU)


def find_number_range(number, aArray):
    number = float(number)
    nPoint = len(aArray)
    for i in range(nPoint - 1):
        if aArray[i + 1] <= number <= aArray[i]:
            return i  # Return the index of the range where the number falls
    return -1


def dggrid_find_index_by_resolution(sDggrid_type, dResolution):
    dResolution = float(dResolution)
    if sDggrid_type == "ISEA3H":
        # unit km
        index = find_number_range(dResolution * 0.001, aISEA3H)
        iResolution_index = index + 1
        pass
    else:
        if sDggrid_type == "ISEA4H":
            index = find_number_range(dResolution * 0.001, aISEA4H)
            iResolution_index = index + 1
            pass
        pass

    return iResolution_index


def dggrid_find_resolution_by_index(sDggrid_type, iResolution_index):
    if sDggrid_type == "ISEA3H":

        dResolution = aISEA3H[iResolution_index - 1] * 1000
        pass
    else:
        if sDggrid_type == "ISEA4H":
            dResolution = aISEA4H[iResolution_index - 1] * 1000
            pass
        pass

    return dResolution


def dggrid_get_total_number_of_cells(sDggrid_type, iResolution_index):
    if sDggrid_type == "ISEA3H":
        # Aperture 3 scaling
        nCell_total = 10 * (3**iResolution_index) + 2
    elif sDggrid_type == "ISEA4H":
        # Aperture 4 scaling
        nCell_total = 10 * (4**iResolution_index) + 2
    else:
        raise ValueError(f"Unsupported DGGRID type: {sDggrid_type}")

    return nCell_total


def create_dggrid_mesh(
    iFlag_global,
    iFlag_save_mesh,
    sFilename_mesh,
    sWorkspace_output,  # for dggrid
    iResolution_index_in=None,
    lMax_cells_per_output_file=None,
    sDggrid_type_in=None,
    iFlag_antarctic_in=None,
    iFlag_arctic_in=None,
    sFilename_boundary_in=None,
):

    # use dggrid table to determine the resolution index
    sFilename_cell = sWorkspace_output + slash + "cells"

    sFormat_mesh = get_vector_format_from_filename(sFilename_mesh)

    if iResolution_index_in is not None:
        iResolution_index = iResolution_index_in
    else:
        iResolution_index = 10

    if sDggrid_type_in is not None:
        sDggrid_type = sDggrid_type_in
    else:
        sDggrid_type = "ISEA3H"  # default

    dResolution = dggrid_find_resolution_by_index(sDggrid_type, iResolution_index)
    print("Resolution is: ", dResolution)
    #
    sResolution = f"{iResolution_index:0d}"

    if sFilename_boundary_in is not None:
        if os.path.isfile(sFilename_boundary_in):
            iFlag_crop = 1
            iFlag_global = 0
            sFilename_crop_geojson = sFilename_boundary_in
        else:
            iFlag_crop = 0
            iFlag_global = 1

    else:
        iFlag_crop = 0

    iFlag_mode = 1

    if iFlag_mode == 1:  # call the binary directly
        # write configuration
        sFilename_config = sWorkspace_output + slash + "dggrid.ini"
        ofs = open(sFilename_config, "w")
        sLine = "dggrid_operation GENERATE_GRID" + "\n"
        ofs.write(sLine)
        sLine = "dggs_type " + sDggrid_type.upper() + "\n"
        ofs.write(sLine)
        sLine = "dggs_res_spec " + sResolution + "\n"
        ofs.write(sLine)

        if iFlag_crop == 1:
            sLine = "clip_region_files " + sFilename_crop_geojson + "\n"
            ofs.write(sLine)
            sLine = "clip_subset_type GDAL" + "\n"
            ofs.write(sLine)

        else:
            pass

        sLine = "update_frequency 5000000" + "\n"
        ofs.write(sLine)

        if lMax_cells_per_output_file is not None:  # split
            lMax_cells_per_output_file = int(lMax_cells_per_output_file)
            sMax_cells_per_output_file = f"{lMax_cells_per_output_file:0d}"
            sLine = "max_cells_per_output_file " + sMax_cells_per_output_file + "\n"
            ofs.write(sLine)
        else:
            pass

        if "shapefile" in sFormat_mesh.lower():
            print(
                "Using DGGRID built in shapefile output format since the output format is shapefile."
            )
            sLine = "cell_output_type SHAPEFILE" + "\n"
            ofs.write(sLine)

            # remove the file extension for shapefile since dggrid will add .shp, .shx, .dbf, etc.
            sFilename_mesh = os.path.splitext(sFilename_mesh)[0]
            sLine = "cell_output_file_name " + sFilename_mesh + "\n"
            ofs.write(sLine)
        else:
            sLine = "cell_output_gdal_format " + sFormat_mesh + "\n"
            ofs.write(sLine)
            sLine = "cell_output_type GDAL" + "\n"
            ofs.write(sLine)
            sLine = "cell_output_file_name " + sFilename_mesh + "\n"
            ofs.write(sLine)

        sLine = "densification 0" + "\n"
        ofs.write(sLine)

        ofs.close()
        # written normal run script
        generate_dggrid_bash_script(sWorkspace_output)
        generate_dggrid_slurm_script(sWorkspace_output)
        os.chdir(sWorkspace_output)
        sCommand = "./run_dggrid.sh"
        print(sCommand)
        # confirm the binary exists
        sFilename_binary = sWorkspace_output + slash + "dggrid"
        if os.path.isfile(sFilename_binary):
            pass
        else:
            print("The binary does not exist: ", sFilename_binary)
            return
        p = subprocess.Popen(sCommand, shell=True)
        p.wait()

    return
