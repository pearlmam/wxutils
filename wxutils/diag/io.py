import os
from pathlib import Path
import h5py
import numpy as np
from importlib.metadata import version
import wxutils.mpitools as mpit
from wxutils.utils import to_cpu
from wxutils.ops.grid import to_cell_centered
import openpmd_api as opmd
import getpass

saveloc = Path('./diags/fields')

class IO():
    def __init__(self,**kw):
        self.path = Path(kw.pop("path","./diags"))
        self.parallel_write = kw.pop("parallel_write",False)
        self._initialized = False
        
    def initialize(self):
        if self._initialized:
            return
        self.mpii = mpit.Info()
        self.author = getpass.getuser()
        self.software = "wxutils"
        self.version = version("wxutils")
        self.initialize_file()
        self._initialized = True
    
    def initialize_file(self):
        raise NotImplementedError("initialize_file is not implemented. Use it to create the data space")
    
    def create_dataset(self):
        raise NotImplementedError("create_dataset is not implemented. Use it to create the specific dataset")
    
    def save(self,data):
        pass
    
    def close():
        pass
    
class VizSchema1D(IO):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.path = self.path / "history.vsh5"
        self.xmf_path = self.path.with_suffix(".xmf")
        self.datasets = []
        self._dataset_meta = {}  # tracks {"dtype": ..., "size": ...} for XDMF

    def initialize_file(self):
        if self.mpii.is_root and not self._initialized:
            os.makedirs(self.path.parent, exist_ok=True)
            with h5py.File(str(self.path), "w") as h5f:
                mesh_group = h5f.create_group("runInfo")
                mesh_group.attrs["software"] = np.bytes_(self.software)
                mesh_group.attrs["version"] = np.bytes_(self.version)
                mesh_group.attrs["vsVersion"] = np.int32(3)
            self._initialized = True

    def create_dataset(self, name, buf_size, dtype=np.float64):
        if self.mpii.is_root:
            if name in self.datasets:
                raise Exception(f"'{name}' already in history dataset")
            self.datasets.append(name)
            self._dataset_meta[name] = {
                "dtype": np.dtype(dtype),
                "size": 0,
            }
            with h5py.File(str(self.path), "a") as h5f:
                timeGroupName = self.get_time_group_name(name)
                mesh_group = h5f.create_group(timeGroupName)
                mesh_group.attrs["vsType"] = np.bytes_("mesh")
                mesh_group.attrs["vsKind"] = np.bytes_("rectilinear")
                mesh_group.attrs["vsAxis0"] = np.bytes_("time")
                mesh_group.attrs["vsAxisLabels"] = np.bytes_("time")

                mesh_group.create_dataset(
                    "time",
                    shape=(0,),
                    maxshape=(None,),
                    chunks=(buf_size,),
                    dtype=dtype,
                )

                dset_var = h5f.create_dataset(
                    name,
                    shape=(0,),
                    maxshape=(None,),
                    chunks=(buf_size,),
                    dtype=dtype,
                )
                dset_var.attrs["vsType"] = np.bytes_("variable")
                dset_var.attrs["vsMesh"] = np.bytes_(timeGroupName)
                dset_var.attrs["vsCentering"] = np.bytes_("nodal")

    def get_time_group_name(self, name):
        return f"timeSeries{name}"

    def _write_xmf_sidecar(self):
        """Writes a relative-path history.xmf readable by both ParaView and VisIt."""
        if not self.datasets:
            return

        h5_name = self.path.name  # relative path: "history.h5"

        # Use the first dataset's time array as the shared X geometry if sizes match,
        # or emit one Grid per dataset so differing lengths never crash ParaView/VisIt.
        grid_blocks = []
        for name in self.datasets:
            meta = self._dataset_meta.get(name, {})
            n_pts = meta.get("size", 0)
            if n_pts == 0:
                continue

            np_dtype = meta.get("dtype", np.dtype(np.float64))
            precision = np_dtype.itemsize
            num_type = "Float" if np.issubdtype(np_dtype, np.floating) else "Int"
            time_group = self.get_time_group_name(name)

            grid_blocks.append(f"""    <Grid Name="{name}" GridType="Uniform">
      <Topology TopologyType="Polyvertex" NumberOfElements="{n_pts}"/>
      <Geometry GeometryType="X_Y">
        <DataItem Dimensions="{n_pts}" NumberType="{num_type}" Precision="{precision}" Format="HDF">
          {h5_name}:/{time_group}/time
        </DataItem>
        <DataItem Dimensions="{n_pts}" NumberType="{num_type}" Precision="{precision}" Format="HDF">
          {h5_name}:/{name}
        </DataItem>
      </Geometry>
      <Attribute Name="time" AttributeType="Scalar" Center="Node">
        <DataItem Dimensions="{n_pts}" NumberType="{num_type}" Precision="{precision}" Format="HDF">
          {h5_name}:/{time_group}/time
        </DataItem>
      </Attribute>
      <Attribute Name="{name}" AttributeType="Scalar" Center="Node">
        <DataItem Dimensions="{n_pts}" NumberType="{num_type}" Precision="{precision}" Format="HDF">
          {h5_name}:/{name}
        </DataItem>
      </Attribute>
    </Grid>""")

        if not grid_blocks:
            return

        xml_content = f"""<?xml version="1.0" ?>
<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>
<Xdmf Version="3.0">
  <Domain>
{chr(10).join(grid_blocks)}
  </Domain>
</Xdmf>
"""
        with open(self.xmf_path, "w") as f:
            f.write(xml_content)

    def save(self, name, data):
        """Collective flush—reduces entire buffered vector across ranks at once."""
        data = to_cpu(data)  # file io on cpu
        timeGroupName = self.get_time_group_name(name)
        x0 = data[0]
        x1 = data[1]
        if self.mpii.is_root:
            n_samples = len(x0)
            with h5py.File(str(self.path), "a") as h5f:
                dset_time = h5f[f"{timeGroupName}/time"]
                dset_var = h5f[name]

                old_size = dset_time.shape[0]
                new_size = old_size + n_samples

                dset_time.resize((new_size,))
                dset_var.resize((new_size,))

                dset_time[old_size:new_size] = x0
                dset_var[old_size:new_size] = x1

            self._dataset_meta[name]["size"] = new_size
            self._write_xmf_sidecar()

    def on_exit(self):
        if self.mpii.is_root:
            self._write_xmf_sidecar()

class OpenPMD(IO):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.suffix_format = kw.pop("suffix_format","%06T")
        self.path = self.path / "diag2"
        self.file_template = f"openpmd_{self.suffix_format}.bp5"
        self.path = Path(kw.pop("path",self.path))
        self.path = self.path / self.file_template
        self._current_step = None  
        
    def initialize(self):
        super().initialize()
        if self.parallel_write or self.mpii.is_root:
            self.series = opmd.Series(self.path, opmd.Access.create)
            self.series.author = self.author
            self.series.set_attribute("dependencies", f"{self.series.software} {self.series.software_version}")
            self.series.set_software(self.software,self.version)
    
    def initialize_file(self,):
        if self.mpii.is_root and not self._initialized:
            os.makedirs(self.path.parent,exist_ok=True)
            with open(self.path.parent/"paraview.pmd", "w") as f:
                f.write(f"openpmd_{self.suffix_format}.bp5\n")
            
    def create_dataset(self,*args,**kwargs):
        # not needed?
        pass
            
    # Inside your existing OpenPMD class:
    def save_particles(self, species_name, data, step, **kw):
        """
        MPI-safe openPMD particle writer.
        `data` is the dict from ParticleSink.get_buffer(species_name)
        or ParticleSink.get_scraped_this_step(species_name).
        """
        if not self._initialized or not (self.parallel_write or self.mpii.is_root):
            return
    
        if self._current_step is not None and self._current_step != step:
            self.series.iterations[self._current_step].close()
            self.series.flush()
        self._current_step = step
    
        t = kw.pop("t", step)
        dt = kw.pop("dt", 1.0)
    
        # Convert all local arrays to CPU contiguous numpy arrays
        local_data = {k: np.ascontiguousarray(to_cpu(v)) for k, v in data.items()}
        n_local = len(local_data.get("x", []))
    
        if self.parallel_write:
            comm = self.mpii.comm
            counts = comm.allgather(n_local)
            n_total = sum(counts)
            offset = sum(counts[:self.mpii.rank])
        else:
            n_total = n_local
            offset = 0
    
        if n_total == 0:
            return
    
        it = self.series.iterations[step]
        it.set_time(t)
        it.set_dt(dt)
        it.set_time_unit_SI(1.0)
        particles = it.particles[species_name]
    
        # Map flat ParticleSink keys to openPMD record/component paths
        record_map = {
            "x": ("position", "x"),
            "z": ("position", "z"),
            "ux": ("momentum", "x"),
            "uy": ("momentum", "y"),
            "uz": ("momentum", "z"),
            "w": ("weighting", opmd.Mesh_Record_Component.SCALAR),
            "nx": ("normal", "x"),
            "nz": ("normal", "z"),
            "stepScraped": ("stepScraped", opmd.Mesh_Record_Component.SCALAR),
            "deltaTimeScraped": ("deltaTimeScraped", opmd.Mesh_Record_Component.SCALAR),
            "timeScraped": ("timeScraped", opmd.Mesh_Record_Component.SCALAR),
        }
    
        for key, arr in local_data.items():
            if key not in record_map:
                continue
            rec_name, comp_name = record_map[key]
            rec = particles[rec_name]
            comp = rec[comp_name]
    
            canonical_dtype = np.dtype(arr.dtype.type)
            if arr.dtype is not canonical_dtype:
                arr = arr.view(canonical_dtype)
    
            pmd_dtype = opmd.determine_datatype(arr.dtype)
            comp.reset_dataset(opmd.Dataset(pmd_dtype, [int(n_total)]))
    
            if n_local > 0:
                comp.store_chunk(arr, [int(offset)], [int(n_local)])
    
        self.series.flush()
        
    def save(self, name, data, step, **kw):
        if not self._initialized or not (self.parallel_write or self.mpii.is_root):
            return 
        ##### close previous iteration
        if self._current_step is not None and self._current_step != step:
            self.series.iterations[self._current_step].close()
            self.series.flush()
        self._current_step = step
        
        ##### prepare inputs
        t = kw.pop("t", step)
        dt = kw.pop("dt", 1.0)
        dxyz = kw.pop("dxyz", 1.0)
        to_center = kw.pop("to_center", False)
        # axis_labels = kw.pop("axis_labels",None)
        data_dict, ndim = self.prepare_data_dict(data, to_center)   
        local_offset = kw.pop("local_offset", [0] * ndim)
        global_offset = kw.pop("global_offset", [0.0] * ndim)
        if isinstance(dxyz, (int, float)):
            dxyz = [float(dxyz)] * ndim
            
        user_global_shape = kw.pop("global_shape", None)
        
        pos_val = 0.5 if to_center else 0.0

        ##### OpenPMD Iteration setup
        it = self.series.iterations[step]
        # it.open()     # use if iteration is expected to be closed
        it.set_time(t)
        it.set_dt(dt)
        it.set_time_unit_SI(1.0)
        mesh = it.meshes[name]
    
        #### setup mesh geometry
        if ndim == 2:
            # Match WarpX 2D C-order layout: (Nz, Nx) with axis_labels ['z', 'x']
            local_offset = [local_offset[1], local_offset[0]]
            global_offset = [global_offset[1], global_offset[0]]
            dxyz = [dxyz[1], dxyz[0]]
            position = [pos_val, pos_val]
            mesh.axis_labels = ['z', 'x']
        else:
            raise ValueError(f"Unsupported data dimension: {ndim}")

        mesh.grid_spacing = dxyz
        mesh.grid_global_offset = global_offset
        mesh.data_order = 'C'

        #### write the data
        for comp_name, comp_data in data_dict.items():
            # Zero-copy transpose view for F-contiguous (Nx, Nz) -> C-contiguous (Nz, Nx)
            data_formatted = self._format_array_shape(comp_data)

            # Detect dataset shape PER COMPONENT
            if user_global_shape is not None:
                g_shape = [g - 1 for g in user_global_shape] if to_center else list(user_global_shape)
                comp_global_shape = [g_shape[1], g_shape[0]] if ndim == 2 else g_shape
            else:
                comp_global_shape = [int(s) for s in data_formatted.shape]

            component = mesh[comp_name]
            component.position = position

            # Canonical dtype view (no copy if already matching)
            canonical_dtype = np.dtype(data_formatted.dtype.type)
            if data_formatted.dtype is not canonical_dtype:
                data_formatted = data_formatted.view(canonical_dtype)

            # Only copies if not already C-contiguous (skipped for F-order input after .T)
            if not data_formatted.flags.c_contiguous:
                data_formatted = np.ascontiguousarray(data_formatted)

            pmd_dtype = opmd.determine_datatype(data_formatted.dtype)
            component.reset_dataset(opmd.Dataset(pmd_dtype, comp_global_shape))

            offset = [int(off) for off in local_offset]
            extent = [int(s) for s in data_formatted.shape]
            component.store_chunk(data_formatted, offset, extent)
    
        # it.close()   # dont close so that additional fields can be added to the iteration
        self.series.flush()
    
    def _format_array_shape(self, data):
        """Returns a 2D [Nz, Nx] view from [Nx, Nz] without copying."""
        return data.T if data.ndim == 2 else data

    
    def prepare_data_dict(self, data, to_center=False):
        if isinstance(data, dict):
            data_dict = data
        else:
            data_dict = {opmd.Mesh_Record_Component.SCALAR: data}
        
        processed_dict = {}
        for comp, arr in data_dict.items():
            # Map literal "scalar" string to the openPMD scalar sentinel
            key = opmd.Mesh_Record_Component.SCALAR if comp == "scalar" else comp
            arr = arr.squeeze()
            if to_center:
                arr = to_cell_centered(arr, comp)
            arr = to_cpu(arr)
            processed_dict[key] = arr
        
        return processed_dict, arr.ndim
     
    
    def close_step(self, step):
        if self._initialized and (self.parallel_write or self.mpii.is_root):
            if step in self.series.iterations:
                self.series.iterations[step].close()
                self.series.flush()
                
    def close(self):
        if self.parallel_write or self.mpii.is_root:
            if self._current_step is not None and self._current_step in self.series.iterations:
                self.series.iterations[self._current_step].close()
            self.series.flush()
            self.series.close()
     
        
def get_warpx_axis_labels(dims):
    dims = str(dims)  
    mapping = {
        "3": ["x", "y", "z"],
        "2": ["x", "y","z"],
        "RZ": ["r", "z"],
        "1": ["z"],
        }

    if dims in mapping:
        return mapping[dims]
    raise ValueError(f"Unsupported WarpX geometry dimension: {dims}")
    
def save_to_npy(field,path,suffix=None):
    global_data = field[...]   # this does an mpi gather on all ranks
    if mpit.get_rank() == 0:
        np.save(path, global_data)        

    
if __name__ == "__main__":
    pass
    

    
    