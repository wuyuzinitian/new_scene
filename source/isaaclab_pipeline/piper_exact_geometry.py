"""Compile-time arm geometry from the unmodified source URDF."""
import hashlib
import xml.etree.ElementTree as ET
import numpy as np


def geometry_header(source,offsets,mount_height):
    root=ET.parse(source).getroot();origins=[];limits=[]
    for i in range(1,7):
        joint=root.find(f'joint[@name="joint{i}"]')
        axis=np.fromstring(joint.find('axis').get('xyz'),sep=' ')
        if not np.array_equal(axis,[0.,0.,1.]):
            raise ValueError('Unexpected arm joint axis; exact native adapter needs review')
        node=joint.find('origin');origins.append(np.r_[
            np.fromstring(node.get('xyz'),sep=' '),np.fromstring(node.get('rpy'),sep=' ')])
        node=joint.find('limit');limits.append([float(node.get('lower')),float(node.get('upper'))])
    def row(values):
        return '{'+','.join(format(float(x),'.17g') for x in values)+'}'
    return ('// Generated from the physical source URDF; no wrist offset removed.\n'+
        'constexpr double kExactOrigins[6][6] = {'+','.join(row(x) for x in origins)+'};\n'+
        'constexpr double kExactLimits[6][2] = {'+','.join(row(x) for x in limits)+'};\n'+
        'constexpr double kExactOffsets[6] = '+row(offsets)+';\n'+
        'constexpr double kExactMount = '+format(mount_height,'.17g')+';\n'+
        'constexpr const char* kExactSourceHash = "'+hashlib.sha256(source.read_bytes()).hexdigest()+'";\n')
