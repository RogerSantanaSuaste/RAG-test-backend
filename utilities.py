# Revisa el identificador de archivo o su contenido para determinar el tipo de documento, .jpeg, .pdf, etc.
def determinar_tipo_documento(tipo_documento):
    if tipo_documento.endswith('.pdf'):
        return 'pdf'
    elif tipo_documento.endswith('.jpeg') or tipo_documento.endswith('.jpg'):
        return 'imagen'
    else:
        return 'desconocido'
    
    
tipos_documentos = ['ine', 'acta_nacimiento', 'curp', 'comprobante_domicilio']