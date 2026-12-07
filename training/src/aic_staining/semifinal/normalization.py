"""Fixed Train-only normalization certificate; no per-image estimation."""
import math

TRAIN_SHA = '8fd16e4632272a849802c05562ec95d4f41950d11441608cb07b133149171fff'
DAPI_SHA = 'f074e92e4894e7b406d1e8a8badb04eaf4f79a45346eec9098b51e52d4f25975'
FIELDS = ('source', 'train_manifest_sha256', 'train_dapi_images_sha256',
          'image_count', 'pixels', 'sum_uint8', 'sum_squared_uint8')

def normalization_from_report(report):
    norm = {k: report[k] for k in FIELDS}
    norm.update(mean=[report['mean']]*3, std=[report['std']]*3)
    validate_fixed_train_normalization(norm)
    return norm

def validate_fixed_train_normalization(norm):
    def require(condition, message):
        if not condition: raise ValueError(message)
    require(isinstance(norm,dict) and set(norm)==set(FIELDS)|{'mean','std'},
            'Require fixed Train population certificate')
    require(norm['source']=='fixed_train_dapi_population_v1'
            and norm['train_manifest_sha256']==TRAIN_SHA and norm['train_dapi_images_sha256']==DAPI_SHA,
            'Normalization must originate from the registered Train DAPI only')
    for key in ('image_count','pixels','sum_uint8','sum_squared_uint8'):
        require(type(norm[key]) is int and norm[key]>0, 'Invalid population count or moment')
    require(norm['image_count']==8180 and norm['pixels']==8180*256*256,
            'Use all fixed Train DAPI pixels once')
    count,total,square=(norm[k] for k in ('pixels','sum_uint8','sum_squared_uint8'))
    require(total<=255*count and square<=255*total, 'Invalid uint8 population moments')
    variance=(square*count-total*total)/(count*count*255*255)
    require(variance>0, 'Constant population cannot define standardization')
    expected=dict(mean=total/count/255,std=math.sqrt(variance))
    for key,value in expected.items():
        require(isinstance(norm[key],list) and len(norm[key])==3
                and all(type(v) in (int,float) and math.isfinite(v)
                        and math.isclose(v,value,rel_tol=0,abs_tol=1e-15) for v in norm[key]),
                'Declared fixed constants differ from measured population moments')
