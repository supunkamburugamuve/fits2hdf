# -*- coding: utf-8 -*-
"""
fitsio.py
=========

FITS I/O for reading and writing to FITS files.
"""

from astropy.io import fits as pf
from astropy.io.fits.verify import VerifyWarning
from astropy.units import Unit, UnrecognizedUnit
import numpy as np
from datetime import datetime
import warnings

from ..idi import *
from .. import idi
from .. import unit_conversion
from ..printlog import PrintLog

# A list of keywords that are mandatory to FITS, but should always be calculated
# By the writing program from the data model, and should not be written to HDF5
restricted_header_keywords = {"XTENSION", "BITPIX", "SIMPLE", "PCOUNT", "GCOUNT",
                              "GROUPS", "EXTEND", "TFIELDS", "EXTNAME"}
restricted_table_keywords = {"TDISP", "TUNIT", "TTYPE", "TFORM", "TBCOL",
                             "TNULL", "TSCAL", "TZERO", "NAXIS"}

# Metadata keys used by fits2hdf for round-trip preservation
FITS2HDF_EXTVER = "_FITS2HDF_EXTVER"
FITS2HDF_COMPRESSED = "_FITS2HDF_COMPRESSED"
FITS2HDF_COMPRESS_TYPE = "_FITS2HDF_COMPRESS_TYPE"
FITS2HDF_TILE_SHAPE = "_FITS2HDF_TILE_SHAPE"
FITS2HDF_QUANTIZE_LEVEL = "_FITS2HDF_QUANTIZE_LEVEL"
FITS2HDF_ORIGINAL_NAME = "_FITS2HDF_ORIGINAL_NAME"
FITS2HDF_HDU_INDEX = "_FITS2HDF_HDU_INDEX"
FITS2HDF_COLUMN_FORMATS = "_FITS2HDF_COLUMN_FORMATS"
FITS2HDF_COLUMN_ORDER = "_FITS2HDF_COLUMN_ORDER"
FITS2HDF_VLEN_COLUMNS = "_FITS2HDF_VLEN_COLUMNS"


def _ensure_python_string(item):
    """Convert any type to a proper Python string for FITS QA columns.
    
    Astropy's FITS Column with QA format requires each element to be a 
    native Python str. This function handles various input types that
    may come from HDF5 variable-length strings.
    
    Parameters
    ----------
    item : any
        The item to convert to a Python string
    
    Returns
    -------
    str
        A native Python string
    """
    if item is None:
        return ''
    
    # Already a Python string - return as-is
    if isinstance(item, str):
        return item
    
    # Bytes - decode to string
    if isinstance(item, bytes):
        return item.decode('utf-8', errors='replace')
    
    # numpy string scalar (np.str_ or np.bytes_)
    if isinstance(item, (np.str_, np.bytes_)):
        result = item.item() if hasattr(item, 'item') else item
        if isinstance(result, bytes):
            return result.decode('utf-8', errors='replace')
        return str(result)
    
    # numpy array - could be character array or array of characters
    if isinstance(item, np.ndarray):
        # Check if it's a 0-d array (scalar in array form)
        if item.ndim == 0:
            result = item.item()
            if isinstance(result, bytes):
                return result.decode('utf-8', errors='replace')
            return str(result)
        
        # Character array - join characters into string
        if item.dtype.kind == 'U':
            # Unicode character array
            return ''.join(str(c) for c in item.flat)
        elif item.dtype.kind == 'S':
            # Byte string array - decode and join
            chars = []
            for c in item.flat:
                if isinstance(c, bytes):
                    chars.append(c.decode('utf-8', errors='replace'))
                else:
                    chars.append(str(c))
            return ''.join(chars)
        elif item.dtype == np.uint8:
            # Byte array - convert to string
            return item.tobytes().decode('utf-8', errors='replace')
        else:
            # Other array types - convert to string representation
            return str(item)
    
    # numpy chararray (special string array type)
    if isinstance(item, np.chararray):
        try:
            chars = item.tolist()
            if isinstance(chars, list):
                result = []
                for c in chars:
                    if isinstance(c, bytes):
                        result.append(c.decode('utf-8', errors='replace'))
                    else:
                        result.append(str(c))
                return ''.join(result)
            elif isinstance(chars, bytes):
                return chars.decode('utf-8', errors='replace')
            else:
                return str(chars)
        except:
            return str(item)
    
    # Any other type - convert via str()
    return str(item)


class DeprecatedGroupsHDUWarning(VerifyWarning):
    """
    Warning message when a deprecated 'group HDU' is found
    """

def fits_format_code_lookup(numpy_dtype, numpy_shape):
    """ Return a FITS format code from a given numpy dtype

    Parameters
    ----------
    numpy_dtype: a numpy dtype object
        Numpy dtype to lookup
    numpy_shape: tuple
        shape of data array to be converted into a FITS format

    Returns
    -------
    fmt_code: string
        FITS format code, e.g. 8A for character string of length 8
    fits_dim: string or None
        Returns fits dimension for TDIM keyword

    Notes
    -----

    FITS format code         Description                     8-bit bytes
    --------------------------------------------------------------------
    L                        logical (Boolean)               1
    X                        bit                             *
    B                        Unsigned byte                   1
    I                        16-bit integer                  2
    J                        32-bit integer                  4
    K                        64-bit integer                  4
    A                        character                       1
    E                        single precision floating point 4
    D                        double precision floating point 8
    C                        single precision complex        8
    M                        double precision complex        16
    P                        array descriptor                8
    Q                        array descriptor                16
    """

    np_type = numpy_dtype.type


    # Get length of array last axis
    fmt_len = 1
    if len(numpy_shape) > 1:
        for ii in numpy_shape[1:]:
            fmt_len *=  ii
        #fmt_len = numpy_shape[-1]
    else:
        fmt_len = 1

    # Handle string types (byte strings, unicode strings, object)
    if np_type is np.string_ or "string" in str(np_type):
        fits_dim = None
        if numpy_dtype.itemsize == 1:
            fits_fmt = "A"
        else:
            fits_fmt = '%iA' % numpy_dtype.itemsize
        return fits_fmt, fits_dim
    
    # Handle Unicode strings (dtype.kind == 'U')
    if numpy_dtype.kind == 'U':
        fits_dim = None
        # Unicode itemsize is 4x the character count
        char_len = numpy_dtype.itemsize // 4 if numpy_dtype.itemsize > 0 else 64
        if char_len == 1:
            fits_fmt = "A"
        else:
            fits_fmt = '%iA' % char_len
        return fits_fmt, fits_dim
    
    # Handle object dtype as variable-length strings (fallback to 64 chars)
    if numpy_dtype.kind == 'O':
        fits_dim = None
        fits_fmt = '64A'  # Default to 64-character string
        return fits_fmt, fits_dim

    else:
        #TODO: handle special case of uint16,32,64, requires BZERO / scale
        dtype_dict = {
            np.uint8:   'B',
            np.uint16:  'J',    # No native FITS equivalent
            np.uint32:  'K',
            np.uint64:  'K',
            np.int8:    'I',    # No native FITS equivalent
            np.int16:   'I',
            np.int32:   'J',
            np.int64:   'K',
            np.float16: 'E',    # No native FITS equivalent
            np.float32: 'E',
            np.float64: 'D',
            np.complex64: 'C',
            np.complex128: 'M',
            np.bool_:      'L'
        }

        fmt_code = dtype_dict.get(np_type)

        if fmt_len > 1:
            fmt_code = "%i%s" % (fmt_len, fmt_code)

        if len(numpy_shape) == 1:
            fits_dim = None
        else:
            #NOTE: Needs to be flipped to be FORTRAN order
            # From FITS spec: The value field of this indexed keyword shall contain a
            # character string describing how to interpret the contents of field n as
            # a multi-dimensional array with a format of “(l, m, n ...)” where l, m, n, ...
            # are the dimensions of the array. The data are ordered such that the array index
            # of the first dimension given (l) is the most rapidly varying and that of the last
            # dimension given is the least rapidly varying.
            fits_dim = str(numpy_shape[1:][::-1])

        return fmt_code, fits_dim

def numpy_dtype_lookup(numpy_dtype):
    """
    Return the local OS datatype for a given dtype

    Notes
    -----
    This is added to workaround a bug in binary table writing,
    whereby an additional byteswap is done that is unnecessary.

    Parameters
    ----------
    numpy_dtype: numpy.dtype
        Numpy datatype

    Returns
    -------
    numpy_local_dtype: numpy.dtype
        Local numpy datatype
    """

    np_type = numpy_dtype.type

    dtype_dict = {
            np.uint8:   'uint8',
            np.uint16:  'uint16',    # No native FITS equivalent
            np.uint32:  'uint32',
            np.uint64:  'uint64',
            np.int8:    'int8',    # No native FITS equivalent
            np.int16:   'int16',
            np.int32:   'int32',
            np.int64:   'int64',
            np.float16: 'float16',    # No native FITS equivalent
            np.float32: 'float32',
            np.float64: 'float64',
            np.complex64: 'complex64',
            np.complex128: 'complex128',
            np.bool_:      'bool',
            np.string_:    'str'
        }

    new_dtype = np.dtype(dtype_dict.get(np_type))
    return new_dtype

def write_headers(hduobj, idiobj):
    """ copy headers over from idiobj to hduobj.

    Need to skip values that refer to columns (TUNIT, TDISP), as
    these are necessarily generated by the table creation

    Parameters
    ----------
    hduobj: astropy FITS HDU (ImageHDU, BintableHDU)
        FITS HDU to which to write header values
    idiobj: IdiImageHdu, IdiTableHdu, IdiPrimaryHdu
        HDU object from which to copy headers from
    verbosity: int
        Level of verbosity, none (0) to all (5)
    """

    header_obj = hduobj
    if not isinstance(hduobj, pf.Header):
        header_obj = hduobj.header

    for key, value in idiobj.header.items():

        try:
            comment = idiobj.header[key+"_COMMENT"]
        except:
            comment = ''

        # Decode byte strings to regular strings for FITS compatibility
        if isinstance(value, bytes):
            value = value.decode('utf-8', errors='replace')
        if isinstance(comment, bytes):
            comment = comment.decode('utf-8', errors='replace')
        if isinstance(key, bytes):
            key = key.decode('utf-8', errors='replace')
        
        # Handle numpy arrays that may contain bytes
        if hasattr(value, 'dtype') and value.dtype.kind == 'S':
            # Byte string array - decode it
            if value.ndim == 0:
                value = value.item().decode('utf-8', errors='replace')
            else:
                value = value[0].decode('utf-8', errors='replace') if len(value) > 0 else ''

        is_comment = key.endswith("_COMMENT")
        is_table   = key[:5] in restricted_table_keywords
        is_table = is_table or key[:4] == "TDIM" or key == "TFIELDS"

        is_basic = key in restricted_header_keywords
        # Skip fits2hdf internal metadata keys
        is_fits2hdf_meta = key.startswith("_FITS2HDF_")
        if is_comment or is_table or is_basic or is_fits2hdf_meta:
            pass
        else:
            # Handle long HIERARCH keywords - truncate value if necessary
            # FITS cards are limited to 80 characters
            # For HIERARCH: "HIERARCH key = 'value' / comment"
            # HIERARCH prefix is 9 chars, ' = ' is 3 chars, quotes are 2 chars
            if len(key) > 8:
                # This will be a HIERARCH card
                # Calculate maximum value length
                # Format: "HIERARCH key = 'value'" (without comment for safety)
                hierarch_overhead = 9 + len(key) + 3  # "HIERARCH " + key + " = "
                if isinstance(value, str):
                    # String values need quotes
                    hierarch_overhead += 2  # quotes
                    max_value_len = 80 - hierarch_overhead - 1  # -1 for safety margin
                    if len(value) > max_value_len:
                        value = value[:max_value_len]
                        comment = ''  # Drop comment to save space
            
            try:
                header_obj[key] = (value, comment)
            except ValueError:
                # If it still fails, try without comment
                try:
                    header_obj[key] = value
                except ValueError:
                    # If still fails, skip this header with a warning
                    import warnings
                    warnings.warn(f"Skipping header '{key}' - value too long for FITS card")

    for histline in idiobj.history:
        # Decode bytes to string if needed
        if isinstance(histline, bytes):
            histline = histline.decode('utf-8', errors='replace')
        header_obj.add_history(histline)

    for commline in idiobj.comment:
        # Decode bytes to string if needed
        if isinstance(commline, bytes):
            commline = commline.decode('utf-8', errors='replace')
        header_obj.add_comment(commline)

    if not isinstance(hduobj, pf.Header):
        hduobj.verify('fix')
    return hduobj

def parse_fits_header(hdul):
    """ Parse a FITS header into something less stupid.

    Parameters
    ----------
    hdul: HDUList
        FITS HDUlist from which to parse the header

    Notes
    -----
    This function takes a fits HDU object and returns:
    header (dict): Dictionary of header values. Header comments
                   are written to [CARDNAME]_COMMENT
    comment (list): Comment cards are parsed and then put into list
                    (order is important)
    history (list): History cards also parsed into a list
    """

    history  = []
    comment = []
    header   = {}

    hdul.verify('fix')

    for card in hdul.header.cards:

        card_id, card_val, card_comment = card
        card_id = card_id.strip()
        comment_id = card_id + "_COMMENT"

        if card_id in (None, '', ' '):
            pass
        elif card_id in restricted_header_keywords:
            pass
        elif card_id[:5] in restricted_table_keywords:
            pass
        elif card_id == "HISTORY":
            history.append(card_val)
        elif card_id == "COMMENT":
            comment.append(card_val)
        else:
            header[card_id] = card_val
            header[comment_id] = card_comment

    return header, comment, history


def create_column(col, original_format=None):
    """
    Create a astropy.io.fits column object from IdiColumn

    This is a helper function that automatically computes a few things
    that should be obvious from the numpy data type and shape, but that
    the fits.column object needs to have set explicitly.

    This fills in format, dim, and array keywords.
    Unit and null are left as keyword arguments.
    Bscale, bzero, disp, start, and ascii are NOT supported.

    Parameters
    ----------
    col: IdiColumn
        IdiColumn object that contains the data array
    original_format: str, optional
        Original FITS format string (for preserving variable-length columns)

    Returns
    -------
    fits_col: pf.Column
        astropy.io.fits column
    """
    name = col.name
    fits_unit = unit_conversion.units_to_fits(col.unit)
    data = col.data
    
    # Check if this is a variable-length column
    is_vlen = original_format and 'Q' in original_format.upper()
    
    if is_vlen and data.dtype == np.dtype('O'):
        # Variable-length column with object array - keep as-is for FITS
        # Determine the element type from the original format
        # Format like '1QB', '1QA', '1QD', '1QE', '1QJ', etc.
        import re
        match = re.search(r'Q([A-Z])', original_format.upper())
        fmt_char = match.group(1) if match else 'B'
        
        # Create the variable-length format
        fits_fmt = 'Q' + fmt_char
        fits_dim = None
        
        # Map format char to numpy dtype for conversion
        fmt_to_dtype = {
            'A': None,  # String - special handling
            'B': np.uint8,
            'I': np.int16,
            'J': np.int32,
            'K': np.int64,
            'E': np.float32,
            'D': np.float64,
            'L': np.bool_,
        }
        target_dtype = fmt_to_dtype.get(fmt_char, np.uint8)
        
        # Ensure data elements are proper arrays or strings
        vlen_data = np.empty(data.shape, dtype=object)
        
        for idx in np.ndindex(data.shape):
            item = data[idx]
            if item is None:
                if fmt_char == 'A':
                    vlen_data[idx] = ''
                else:
                    vlen_data[idx] = np.array([], dtype=target_dtype)
            elif fmt_char == 'A':
                # String type - must be a Python str for astropy QA columns
                vlen_data[idx] = _ensure_python_string(item)
            elif isinstance(item, np.ndarray):
                vlen_data[idx] = item.astype(target_dtype) if target_dtype else item
            elif isinstance(item, (bytes, bytearray)):
                # Check if it's a string representation of an empty array
                item_str = item.decode('utf-8', errors='replace') if isinstance(item, bytes) else item.decode('utf-8', errors='replace')
                if item_str.strip() in ('[]', ''):
                    vlen_data[idx] = np.array([], dtype=target_dtype)
                else:
                    # Try to interpret as binary data
                    try:
                        vlen_data[idx] = np.frombuffer(item, dtype=target_dtype)
                    except ValueError:
                        # If buffer size is wrong, try to parse as string
                        try:
                            import ast
                            parsed = ast.literal_eval(item_str)
                            vlen_data[idx] = np.array(parsed, dtype=target_dtype)
                        except:
                            vlen_data[idx] = np.array([], dtype=target_dtype)
            else:
                try:
                    vlen_data[idx] = np.asarray(item, dtype=target_dtype)
                except:
                    vlen_data[idx] = np.array([], dtype=target_dtype)
        
        fits_col = pf.Column(name=name, format=fits_fmt, unit=fits_unit,
                             array=vlen_data, dim=fits_dim)
        return fits_col
    
    # Standard column handling
    fits_fmt, fits_dim = fits_format_code_lookup(col.dtype, col.shape)
    local_type = numpy_dtype_lookup(col.data.dtype)
    
    try:
        data = col.data.astype(local_type)
    except (ValueError, TypeError):
        # If conversion fails (e.g., string data that can't be converted to numeric),
        # keep the data as-is and recalculate the format code
        data = col.data
        # Decode bytes to strings if needed
        if data.dtype.kind == 'S' or data.dtype.kind == 'O':
            try:
                # Try to decode byte strings
                if data.dtype.kind == 'S':
                    data = np.array([x.decode('utf-8', errors='replace') if isinstance(x, bytes) else str(x) for x in data.flat]).reshape(data.shape)
                fits_fmt, fits_dim = fits_format_code_lookup(data.dtype, data.shape)
            except Exception:
                pass
    
    # Ensure we always have a valid format code
    if fits_fmt is None:
        # Fallback: determine format from actual data
        fits_fmt, fits_dim = fits_format_code_lookup(data.dtype, data.shape)
        if fits_fmt is None:
            # Ultimate fallback: treat as string
            max_len = 64
            if data.dtype.kind in ('S', 'U'):
                max_len = data.dtype.itemsize if data.dtype.kind == 'S' else data.dtype.itemsize // 4
            elif data.dtype.kind == 'O' and len(data) > 0:
                try:
                    max_len = max(len(str(x)) for x in data.flat if x is not None)
                    max_len = max(max_len, 1)  # At least 1 character
                except:
                    max_len = 64
            fits_fmt = '%iA' % max_len

    fits_col = pf.Column(name=name, format=fits_fmt, unit=fits_unit,
                         array=data, dim=fits_dim)

    return fits_col



def read_fits(infile, verbosity=0):
    """
    Read and load contents of a FITS file

    Parameters
    ----------
    infile: str
        File path of input file
    verbosity: int
        Verbosity level of output, 0 (none) to 5 (all)
    """

    pp = PrintLog(verbosity=verbosity)
    ff = pf.open(infile)


    hdul_idi = idi.IdiHdulist()

    hdul_idi.fits = ff

    # Track HDU names to handle duplicates
    name_counts = {}
    unnamed_idx = 0
    
    for hdu_index, hdul_fits in enumerate(ff):
        original_name = hdul_fits.name
        
        # Handle unnamed HDUs
        if original_name in ('', None, ' '):
            original_name = "HDU%i" % unnamed_idx
            unnamed_idx += 1
        
        # Get the EXTVER (extension version) if it exists
        extver = hdul_fits.header.get('EXTVER', 1)
        
        # Create a unique name for storage
        # If this name already exists, append the version or index
        storage_name = original_name
        if original_name in name_counts:
            name_counts[original_name] += 1
            # Use EXTVER if available and > 1, otherwise use count
            if extver > 1:
                storage_name = f"{original_name}_v{extver}"
            else:
                storage_name = f"{original_name}_{name_counts[original_name]}"
        else:
            name_counts[original_name] = 0
            # Even for first occurrence, store with version if EXTVER > 1
            if extver > 1:
                storage_name = f"{original_name}_v{extver}"

        header, history, comment = parse_fits_header(hdul_fits)
        
        # Store metadata for round-trip preservation
        header[FITS2HDF_ORIGINAL_NAME] = original_name
        header[FITS2HDF_HDU_INDEX] = hdu_index
        header[FITS2HDF_EXTVER] = extver

        ImageHDU   = pf.hdu.ImageHDU
        PrimaryHDU = pf.hdu.PrimaryHDU
        compHDU    = pf.hdu.CompImageHDU
        groupsHDU  = pf.hdu.groups.GroupsHDU

        if isinstance(hdul_fits, ImageHDU) or isinstance(hdul_fits, PrimaryHDU):
            pp.debug("Adding Image HDU %s" % hdul_fits)
            try:
                if isinstance(hdul_fits, groupsHDU):
                    # We have a random group table, yuck
                    hdul_idi.add_table_hdu(storage_name, data=hdul_fits.data[:],
                                           header=header, history=history, comment=comment)
                elif hdul_fits.size == 0:
                    hdul_idi.add_primary_hdu(storage_name,
                                              header=header, history=history, comment=comment)
                elif hdul_fits.is_image:
                    hdul_idi.add_image_hdu(storage_name, data=hdul_fits.data[:],
                                           header=header, history=history, comment=comment)
                else:
                    # We have a random group table, yuck
                    hdul_idi.add_table_hdu(storage_name, data=hdul_fits.data[:],
                                           header=header, history=history, comment=comment)
            except TypeError:
                # Primary groups HDUs can raise this error with no data
                hdul_idi.add_primary_hdu(storage_name,
                                         header=header, history=history, comment=comment)

        elif isinstance(hdul_fits, compHDU):
            pp.debug("Adding Compressed Image HDU %s" % hdul_fits)
            # Store compression metadata for round-trip
            header[FITS2HDF_COMPRESSED] = True
            header[FITS2HDF_COMPRESS_TYPE] = hdul_fits.compression_type if hasattr(hdul_fits, 'compression_type') else 'RICE_1'
            # Store tile shape as a string to preserve it
            if hasattr(hdul_fits, 'tile_shape') and hdul_fits.tile_shape is not None:
                header[FITS2HDF_TILE_SHAPE] = str(hdul_fits.tile_shape)
            # Store quantize_level - check header for ZQUANTIZ keyword
            # NONE means no quantization (lossless for integers, best for floats)
            if hasattr(hdul_fits, '_header'):
                zquantiz = hdul_fits._header.get('ZQUANTIZ', None)
                if zquantiz is not None:
                    header[FITS2HDF_QUANTIZE_LEVEL] = zquantiz
            hdul_idi.add_image_hdu(storage_name, data=hdul_fits.data[:],
                                   header=header, history=history, comment=comment)
        else:
            pp.debug("Adding Tablular HDU %s" % hdul_fits)
            # Data is tabular
            # Store original column formats, order, and variable-length info for round-trip
            col_formats = {}
            col_order = []
            vlen_columns = {}  # columns with variable-length arrays
            if hasattr(hdul_fits, 'columns') and hdul_fits.columns is not None:
                for col in hdul_fits.columns:
                    col_formats[col.name] = col.format
                    col_order.append(col.name)
                    # Check for variable-length columns (Q prefix in format)
                    if col.format and 'Q' in col.format.upper():
                        vlen_columns[col.name] = col.format
            
            # Read using hdu index to handle duplicate names
            try:
                tbl_data = Table.read(infile, hdu=hdu_index)
            except Exception:
                # Fallback to reading by name
                tbl_data = Table.read(infile, hdu=original_name)
            
            idi_tbl = IdiTableHdu(storage_name, tbl_data)
            
            # Store column format, order, and vlen info in header
            if col_formats:
                header[FITS2HDF_COLUMN_FORMATS] = str(col_formats)
            if col_order:
                header[FITS2HDF_COLUMN_ORDER] = str(col_order)
            if vlen_columns:
                header[FITS2HDF_VLEN_COLUMNS] = str(vlen_columns)
            
            hdul_idi.add_table_hdu(storage_name,
                                   header=header, data=idi_tbl, history=history, comment=comment)

    return hdul_idi

def create_fits(hdul, verbosity=0):
    """
    Export HDU to FITS file in memory.

    Returns an in-memory HDUlist, does not write to file.

    Parameters
    ----------
    hdul: IdiHduList
        An IDI HDU list object to convert into a pyfits /
        astropy HDUlist() object in memory
    verbosity: int
        verbosity level, 0 (none) to 5 (all)
    """
    pp = PrintLog(verbosity=verbosity)
    
    # Sort HDUs by their original index if available
    hdu_items = list(hdul.items())
    def get_hdu_index(item):
        name, idiobj = item
        if hasattr(idiobj, 'header') and idiobj.header:
            return idiobj.header.get(FITS2HDF_HDU_INDEX, 999)
        return 999
    hdu_items.sort(key=get_hdu_index)
    
    # Create a new hdulist
    hdulist = pf.HDUList()
    
    for name, idiobj in hdu_items:
        pp.debug("%s %s" % (name, idiobj))
        
        # Get original name from metadata if available
        original_name = name
        extver = 1
        if hasattr(idiobj, 'header') and idiobj.header:
            original_name = idiobj.header.get(FITS2HDF_ORIGINAL_NAME, name)
            extver = idiobj.header.get(FITS2HDF_EXTVER, 1)
            # Handle bytes
            if isinstance(original_name, bytes):
                original_name = original_name.decode('utf-8', errors='replace')
            if hasattr(original_name, 'item'):
                original_name = original_name.item()
                if isinstance(original_name, bytes):
                    original_name = original_name.decode('utf-8', errors='replace')
            if hasattr(extver, 'item'):
                extver = int(extver.item())

        if isinstance(idiobj, IdiPrimaryHdu):
            pp.pp("Creating Primary HDU %s" % idiobj)
            new_hdu = pf.PrimaryHDU()
            new_hdu = write_headers(new_hdu, idiobj)
            hdulist.insert(0, new_hdu)

        elif isinstance(idiobj, IdiImageHdu):
            pp.pp("Creating Image HDU %s" % idiobj)
            
            # Check if this was originally a compressed HDU
            is_compressed = False
            compress_type = 'RICE_1'
            tile_shape = None
            quantize_level = None
            if hasattr(idiobj, 'header') and idiobj.header:
                is_compressed = idiobj.header.get(FITS2HDF_COMPRESSED, False)
                compress_type = idiobj.header.get(FITS2HDF_COMPRESS_TYPE, 'RICE_1')
                if isinstance(compress_type, bytes):
                    compress_type = compress_type.decode('utf-8')
                if hasattr(compress_type, 'item'):
                    compress_type = compress_type.item()
                    if isinstance(compress_type, bytes):
                        compress_type = compress_type.decode('utf-8')
                
                # Get tile_shape from metadata
                tile_shape_str = idiobj.header.get(FITS2HDF_TILE_SHAPE, None)
                if tile_shape_str is not None:
                    if isinstance(tile_shape_str, bytes):
                        tile_shape_str = tile_shape_str.decode('utf-8')
                    if hasattr(tile_shape_str, 'item'):
                        tile_shape_str = tile_shape_str.item()
                        if isinstance(tile_shape_str, bytes):
                            tile_shape_str = tile_shape_str.decode('utf-8')
                    # Parse the tuple string like "(1, 4072)"
                    try:
                        tile_shape = eval(tile_shape_str)
                    except:
                        tile_shape = None
                
                # Get quantize_level from metadata
                quantize_level_val = idiobj.header.get(FITS2HDF_QUANTIZE_LEVEL, None)
                if quantize_level_val is not None:
                    if isinstance(quantize_level_val, bytes):
                        quantize_level_val = quantize_level_val.decode('utf-8')
                    if hasattr(quantize_level_val, 'item'):
                        quantize_level_val = quantize_level_val.item()
                        if isinstance(quantize_level_val, bytes):
                            quantize_level_val = quantize_level_val.decode('utf-8')
                    # Handle 'NONE' string which means no quantization
                    if quantize_level_val == 'NONE':
                        quantize_level = 0  # 0 means lossless in astropy
                    elif isinstance(quantize_level_val, (int, float)):
                        quantize_level = quantize_level_val
            
            if original_name == "PRIMARY" or name == "PRIMARY":
                new_hdu = pf.PrimaryHDU()
                new_hdu = write_headers(new_hdu, idiobj)
                try:
                    new_hdu.data = idiobj.data
                    hdulist.insert(0, new_hdu)
                except KeyError:
                    print(idiobj)
                    raise
            else:
                if is_compressed and idiobj.data is not None:
                    # Create a compressed image HDU with preserved parameters
                    try:
                        comp_kwargs = {
                            'data': idiobj.data,
                            'name': original_name,
                            'compression_type': compress_type
                        }
                        if tile_shape is not None:
                            comp_kwargs['tile_shape'] = tile_shape
                        if quantize_level is not None:
                            comp_kwargs['quantize_level'] = quantize_level
                        
                        new_hdu = pf.CompImageHDU(**comp_kwargs)
                    except Exception as e:
                        pp.warn(f"Could not create compressed HDU: {e}, falling back to ImageHDU")
                        new_hdu = pf.ImageHDU()
                        new_hdu.data = idiobj.data
                        new_hdu.name = original_name
                else:
                    new_hdu = pf.ImageHDU()
                    new_hdu.data = idiobj.data
                    new_hdu.name = original_name
                
                new_hdu = write_headers(new_hdu, idiobj)
                
                # Set EXTVER if > 1
                if extver > 1:
                    new_hdu.header['EXTVER'] = extver
                
                hdulist.append(new_hdu)

        elif isinstance(idiobj, IdiTableHdu):
            if original_name == "PRIMARY":
                pp.warn("Groups HDU has been converted to a binary table")
                warnings.warn("PRIMARY GroupsHDU has been converted to a binary table", DeprecatedGroupsHDUWarning)
                original_name = "PRIDATA"

            pp.pp("Creating Table HDU %s" % idiobj)
            
            # Get the preserved column order, formats, and vlen info if available
            col_order = None
            col_formats = {}
            vlen_columns = {}
            
            if hasattr(idiobj, 'header') and idiobj.header:
                # Get column order
                col_order_str = idiobj.header.get(FITS2HDF_COLUMN_ORDER, None)
                if col_order_str is not None:
                    if isinstance(col_order_str, bytes):
                        col_order_str = col_order_str.decode('utf-8')
                    if hasattr(col_order_str, 'item'):
                        col_order_str = col_order_str.item()
                        if isinstance(col_order_str, bytes):
                            col_order_str = col_order_str.decode('utf-8')
                    try:
                        col_order = eval(col_order_str)
                    except:
                        col_order = None
                
                # Get original column formats
                col_formats_str = idiobj.header.get(FITS2HDF_COLUMN_FORMATS, None)
                if col_formats_str is not None:
                    if isinstance(col_formats_str, bytes):
                        col_formats_str = col_formats_str.decode('utf-8')
                    if hasattr(col_formats_str, 'item'):
                        col_formats_str = col_formats_str.item()
                        if isinstance(col_formats_str, bytes):
                            col_formats_str = col_formats_str.decode('utf-8')
                    try:
                        col_formats = eval(col_formats_str)
                    except:
                        col_formats = {}
                
                # Get variable-length column info
                vlen_str = idiobj.header.get(FITS2HDF_VLEN_COLUMNS, None)
                if vlen_str is not None:
                    if isinstance(vlen_str, bytes):
                        vlen_str = vlen_str.decode('utf-8')
                    if hasattr(vlen_str, 'item'):
                        vlen_str = vlen_str.item()
                        if isinstance(vlen_str, bytes):
                            vlen_str = vlen_str.decode('utf-8')
                    try:
                        vlen_columns = eval(vlen_str)
                    except:
                        vlen_columns = {}
            
            # Use preserved column order if available, otherwise use current order
            if col_order:
                # Filter to only columns that exist in the current table
                ordered_cols = [cn for cn in col_order if cn in idiobj.colnames]
                # Add any new columns not in the original order
                for cn in idiobj.colnames:
                    if cn not in ordered_cols:
                        ordered_cols.append(cn)
            else:
                ordered_cols = idiobj.colnames
            
            fits_cols = []
            for cn in ordered_cols:
                col = idiobj[cn]
                # Get original format for this column (for vlen handling)
                orig_fmt = col_formats.get(cn, None)
                fits_col = create_column(col, original_format=orig_fmt)
                pp.debug(col.data.shape)

                fits_cols.append(fits_col)

            table_def = pf.ColDefs(fits_cols)
            pp.pp(table_def)
            print(table_def)

            new_hdu = pf.BinTableHDU.from_columns(table_def, name=original_name)
            new_hdu = write_headers(new_hdu, idiobj)
            new_hdu.name = original_name
            
            # Set EXTVER if > 1
            if extver > 1:
                new_hdu.header['EXTVER'] = extver
            
            new_hdu.verify()
            hdulist.append(new_hdu)
            hdulist.verify()

    now = datetime.now()
    now_str = now.strftime("%Y-%M-%dT%H:%M")
    hdulist[0].header.add_history("%s File written by fits2hdf" %now_str)
    return hdulist



def export_fits(hdul, outfile, verbosity=0, overwrite=True, checksum=False):
    """
    Export HDU list to file

    Parameters
    ----------
    hdul: IdiHduList
        HDU list to write to file
    outfile: str
        Filename of ourput file
    verbosity: int
        verbosity of output, 0 (none) to 5 (all)
    overwrite: bool
        If True, overwrite existing file. Default is True.
    checksum: bool
        If True, compute and add checksums to the FITS file. Default is False
        because checksum calculation has compatibility issues with variable-length
        array columns in some versions of astropy/numpy.
    """
    fits_hdulist = create_fits(hdul, verbosity=verbosity)
    # Write to file
    fits_hdulist.writeto(outfile, checksum=checksum, output_verify='fix', overwrite=overwrite)
