# -*- coding: utf-8 -*-

"""
hdfcompress.py
==============

Helper functions for writing bitshuffled compressed datatsets
"""

import numpy as np
import h5py
from h5py import h5f, h5d, h5z, h5t, h5s, filters
from ..idi import IdiTableHdu
from .. import printlog

try:
    from bitshuffle import h5
    USE_BITSHUFFLE = True
except ImportError:
    USE_BITSHUFFLE = False

def guess_chunk(shape):
    """ Guess the optimal chunk size for a given shape
    :param shape: shape of dataset
    :return: chunk guess (tuple)

    #TODO: Make this better
    """
    ndim = len(shape)

    if ndim == 1:
        chunks = (min((shape[0], 1024)), )
    elif ndim == 2:
        chunks = (min((shape[0], 256)), min((shape[1], 256)))
    elif ndim == 3:
        chunks = (min((shape[0], 128)), min((shape[1], 128)),
                  min((shape[2], 16)))
    elif ndim == 4:
        chunks = (min((shape[0], 128)), min((shape[1], 128)),
                  min((shape[2], 16)),  min((shape[2], 16)))
    elif ndim == 5:
        chunks = (min((shape[0], 1)),
                  min((shape[1], 10)),
                  min((shape[2], 128)),
                  min((shape[3], 16)),
                  min((shape[4], 16))
                  )
    elif ndim >= 6:
        chunks = map(int, ((np.ceil(np.array(shape) / 32) + 1)))
        chunks = tuple(chunks)
    else:
        raise RuntimeError("Couldn't handle shape %s" % str(shape))
    return chunks

def create_compressed(hgroup, name, data, **kwargs):
    """
    Add a compressed dataset to a given group.

    Use bitshuffle compression and LZ4 to compress a dataset.

    hgroup: h5py group in which to add dataset
    name:   name of dataset
    data:   data to write
    chunks: chunk size
    """

    # Check explicitly for bitshuffle, as it is not part of h5py
    compression = ''
    if 'compression' in kwargs:
        compression = kwargs['compression']

    #print name, shape, dtype, chunks
    if compression == 'bitshuffle' and USE_BITSHUFFLE:

        if 'chunks' not in kwargs:
            kwargs['chunks'] = guess_chunk(data.shape)
            chunks = kwargs['chunks']

        #print "Creating bitshuffled dataset %s" % hgroup
        h5.create_dataset(hgroup, name, data.shape, data.dtype, chunks,
                          filter_pipeline=(32008,),
                          filter_flags=(h5z.FLAG_MANDATORY,),
                          filter_opts=((0, h5.H5_COMPRESS_LZ4),),
                          )
    else:
        #print "Creating dataset %s" % hgroup
        hgroup.create_dataset(name, data.shape, data.dtype, **kwargs)

    hgroup[name][:] = data

    return hgroup[name]

def _detect_vlen_element_type(data):
    """Detect the element type of a variable-length object array.
    
    Returns: (base_dtype, is_vlen, is_chararray) tuple
        base_dtype: numpy dtype of array elements, or None for strings
        is_vlen: True if this is a variable-length array
        is_chararray: True if elements are character arrays (need joining)
    """
    if data.dtype != np.dtype('O'):
        return None, False, False
    
    # First pass: look for non-empty arrays to determine type
    empty_array_dtype = None
    for item in data.flat:
        if item is None:
            continue
        if isinstance(item, np.chararray):
            # Character array - needs to be joined into string
            return None, True, True
        if isinstance(item, np.ndarray):
            # Remember dtype even for empty arrays
            if len(item) == 0:
                empty_array_dtype = item.dtype
                continue
            # Check if it's a character/string array
            if item.dtype.kind in ('U', 'S'):
                if item.dtype.itemsize <= 4:  # Single characters
                    return None, True, True  # Treat as chararray
                else:
                    return None, True, False  # Already strings
            # Return the dtype of the array
            return item.dtype, True, False
        elif isinstance(item, (bytes, bytearray)):
            return np.uint8, True, False
        elif isinstance(item, str):
            return None, True, False  # String type
    
    # If we found empty arrays but no non-empty ones, use the empty array's dtype
    if empty_array_dtype is not None:
        if empty_array_dtype.kind in ('U', 'S'):
            return None, True, False  # String type
        return empty_array_dtype, True, False
    
    # Default to string
    return None, True, False


def _convert_object_array(data, return_vlen_info=False):
    """ Convert object dtype array to HDF5-compatible format.
    
    Object dtype arrays (dtype('O')) are not supported by HDF5.
    This function converts them to variable-length arrays of the appropriate type.
    
    :param data: numpy array with object dtype
    :param return_vlen_info: if True, return tuple (converted_data, element_dtype)
    :return: converted data suitable for HDF5, or tuple if return_vlen_info=True
    """
    if data.dtype != np.dtype('O'):
        if return_vlen_info:
            return data, None
        return data
    
    # Detect the element type
    elem_dtype, is_vlen, is_chararray = _detect_vlen_element_type(data)
    
    if not is_vlen:
        # Not a variable-length array - use string conversion
        str_data = np.array([str(x) if x is not None else '' for x in data.flat])
        str_data = str_data.reshape(data.shape)
        result = str_data.astype(h5py.special_dtype(vlen=str))
        if return_vlen_info:
            return result, None
        return result
    
    if elem_dtype is None:
        # Variable-length strings
        vlen_dt = h5py.special_dtype(vlen=str)
        result = np.empty(data.shape, dtype=object)
        
        for idx in np.ndindex(data.shape):
            item = data[idx]
            if item is None:
                result[idx] = ''
            elif isinstance(item, str):
                result[idx] = item
            elif isinstance(item, bytes):
                result[idx] = item.decode('utf-8', errors='replace')
            elif isinstance(item, np.chararray):
                # Character array - join into string
                result[idx] = ''.join(item.tolist())
            elif isinstance(item, np.ndarray):
                # Array of characters or bytes
                if item.dtype.kind == 'U':
                    # Unicode character array - join into string
                    result[idx] = ''.join(item.flat)
                elif item.dtype.kind == 'S':
                    # Byte string array - decode and join
                    result[idx] = b''.join(item.flat).decode('utf-8', errors='replace')
                elif item.dtype == np.uint8:
                    result[idx] = item.tobytes().decode('utf-8', errors='replace')
                else:
                    result[idx] = str(item)
            else:
                result[idx] = str(item)
        
        result = result.astype(vlen_dt)
        if return_vlen_info:
            return result, 'str'
        return result
    
    # Variable-length numeric arrays
    # Map numpy dtype to HDF5 vlen dtype
    vlen_dt = h5py.special_dtype(vlen=elem_dtype)
    result = np.empty(data.shape, dtype=object)
    
    for idx in np.ndindex(data.shape):
        item = data[idx]
        if item is None:
            result[idx] = np.array([], dtype=elem_dtype)
        elif isinstance(item, np.ndarray):
            result[idx] = item.astype(elem_dtype)
        elif isinstance(item, (bytes, bytearray)):
            result[idx] = np.frombuffer(item, dtype=elem_dtype)
        else:
            try:
                result[idx] = np.array(item, dtype=elem_dtype)
            except:
                result[idx] = np.array([], dtype=elem_dtype)
    
    result = result.astype(vlen_dt)
    if return_vlen_info:
        return result, elem_dtype
    return result


def create_dataset(hgroup, name, data, **kwargs):
    """ Create dataset from data, will attempt to compress

    :param hgroup: h5py group in which to add dataset
    :param name: name of dataset
    :param data: data to write
    """


    verbosity = 0
    if 'verbosity' in kwargs:
        verbosity = kwargs.pop('verbosity')

    pp = printlog.PrintLog(verbosity)

    np_types = [
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.float16,
            np.float32,
            np.float64,
            np.complex64,
            np.complex128,
            np.void]

    np_types = set(np_types)

    # Handle object dtype arrays by converting to variable-length strings
    if data.dtype == np.dtype('O'):
        pp.debug("Converting object dtype to vlen string for %s" % name)
        data = _convert_object_array(data)

    #print name, str(data.dtype)
    #print data.dtype.type, data.dtype.type in np_types
    if data.dtype.type in np_types and not isinstance(data, IdiTableHdu):
        pp.debug("Creating compressed %s" % name)
        dset = create_compressed(hgroup, name, data, **kwargs)
    else:
        try:
            pp.debug("Creating non-compressed %s" % name)
            dset = hgroup.create_dataset(name, data=data)
        except TypeError:
            #print name, data.dtype
            raise

    return dset
