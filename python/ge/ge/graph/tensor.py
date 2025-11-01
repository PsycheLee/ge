import ctypes
from typing import List, Any, Union, TYPE_CHECKING
from ge._capi.pygraph_wrapper import graph_lib
from ge._capi.pyes_graph_builder_wrapper import esb_lib

from .types import DataType, Format

if TYPE_CHECKING:
    from ge.es.graph_builder import GraphBuilder

UnionTensorDataType = Union[List[int], List[float], List[str], List[bool]]

class Tensor:
    def __init__(
        self, 
        data: UnionTensorDataType = None,
        file_path: str = None, 
        dims: List[int] = None, 
        data_type: DataType = None, 
        format: Format = None
        ) -> None:
        """
        Example
        >>> Tensor(data, None, dims, data_type, format)
        >>> Tensor(None, file_path, dims, data_type, format)
        """
        self._handle = None
        if data is not None and file_path is not None:
            raise RuntimeError("Tensor should be created either by data or by file")
        elif data is not None and file_path is None:
            print(f"entering _create_from_data")
            self._create_from_data(data, dims, data_type, format)
        elif data is None and file_path is not None:
            print(f"entering _create_from_file")
            self._create_from_file(file_path, dims, data_type, format)
        else:
            print(f"entering no args")
            self._handle = graph_lib.GeApiWrapper_Tensor_CreateTensor()
        if not self._handle:
            raise RuntimeError("Failed to create Tensor")
        self._owns_handle = True
        self._owner = None

    def _create_from_data(
        self, 
        data: UnionTensorDataType = None, 
        dims: List[int] = None, 
        data_type: DataType = None, 
        format: Format = None):
        """Create Tensor from data."""
        if not isinstance(data, list):
            raise TypeError("data should be List")
        if all(isinstance(x, bool) for x in data):
            c_data_array = (ctypes.c_bool * len(data))(*data)
        elif all(isinstance(x, int) for x in data):
            c_data_array = (ctypes.c_int * len(data))(*data)
        elif all(isinstance(x, float) for x in data):
            c_data_array = (ctypes.c_float * len(data))(*data)
        elif all(isinstance(x, str) for x in data):
            c_data_array = (ctypes.c_char_p * len(data))(*[a_str.encode("utf-8") for a_str in data])
        else:
            raise RuntimeError("Failed to create Tensor")
        c_dims_array = (ctypes.c_int64 * len(dims))(*dims)
        self._handle = esb_lib.EsCreateEsCTensor(c_data_array, c_dims_array, len(dims), data_type, format)

    def _create_from_file(
        self, 
        file_path: str = None,
        dims: List[int] = None, 
        data_type: DataType = None, 
        format: Format = None):
        """Create Tensor from file."""
        c_dims_array = (ctypes.c_int64 * len(dims))(*dims)
        file_path_bytes = file_path.encode("utf-8")
        self._handle = esb_lib.EsCreateEsCTensorFromFile(file_path_bytes, c_dims_array, len(dims), data_type, format)

    def __del__(self) -> None:
        """Clean up resources."""
        graph_lib.GeApiWrapper_Tensor_DestroyEsCTensor(self._handle)  # _handle must be valid
        self._handle = None

    def __copy__(self) -> None:
        """Copy is not supported."""
        raise RuntimeError("Tensor does not support copy")

    def __deepcopy__(self, memodict) -> None:
        """Deep copy is not supported."""
        raise RuntimeError("Tensor does not support deepcopy")
    
    def _create_from_file(
        self, 
        file_path: str,  
        dims: List[int] = None, 
        data_type: DataType = None, 
        format: Format = None):
        file_path_bytes = file_path.encode("utf-8")
        c_dims_array = (ctypes.c_int64 * len(dims))(*dims)
        esb_lib.EsCreateEsCTensorFromFile(file_path_bytes, c_dims_array, len(dims), data_type, format)

    def _transfer_ownership_when_pass_as_attr(self, new_owner: 'GraphBuilder') -> None:
        """Transfer ownership of the C++ resource to new_owner.
        
        After calling this method, Python will no longer destroy the underlying
        C++ Tensor object. This is called automatically when a Tenensor is passed
        as an attribute.
        
        Args:
            new_owner: The object that will manage the C++ resource (typically a GraphBuilder).
                       this Tensor will hold a reference to keep the new_owner alive.
        """
        if self._owner is not None:
            raise RuntimeError("Tensor already has an new owner builder :{}, cannot transfer ownership again"
                               .format(self._owner.name))
        self._owns_handle = False
        self._owner = new_owner  # Keep reference to prevent premature GC

    def set_format(self, format: Format) -> 'Tensor':
        """Set format of tensor.

        Args:
            format: format to be set.

        Raises:
            TypeError: If format is not a Format.
            RuntimeError: If setting format operation fails.
        """
        if not isinstance(format, Format):
            raise TypeError("Format must be a Format")

        format_ref = ctypes.byref(ctypes.c_int(format.value))
        ret = graph_lib.GeApiWrapper_Tensor_SetFormat(self._handle, format_ref)
        if ret != 0:  # GRAPH_SUCCESS
            raise RuntimeError(f"Failed to set format {format}")
        return self
        
    def get_format(self) -> Format:
        """Get format of tensor.

        Returns:
            Format of tensor

        Raises:
            ValueError: If return format is not a Format.
        """
        res = graph_lib.GeApiWrapper_Tensor_GetFormat(self._handle)
        return Format(res)


    def set_data_type(self, data_type: DataType) -> 'Tensor':
        """Set datatype of tensor.

        Args:
            data_type: datatype to be set.

        Raises:
            TypeError: If datatype is not a DataType.
            RuntimeError: If setting datatype operation fails.
        """
        if not isinstance(data_type, DataType):
            raise TypeError("Data_type must be a DataType")

        datatype_ref = ctypes.byref(ctypes.c_int(data_type.value))
        ret = graph_lib.GeApiWrapper_Tensor_SetDataType(self._handle, datatype_ref)
        if ret != 0:  # GRAPH_SUCCESS
            raise RuntimeError(f"Failed to set datatype {data_type}")
        return self

    def get_data_type(self) -> DataType:
        """Get dataype of tensor.

        Returns:
            DataType of tensor

        Raises:
            ValueError: If return dataype is not a DataType.
        """
        res = graph_lib.GeApiWrapper_Tensor_GetDataType(self._handle)
        return DataType(res)


