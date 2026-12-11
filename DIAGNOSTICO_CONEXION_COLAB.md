# Bloqueo al pulsar Ejecutar

## Actualización: T4 asignada y controlador Jupyter bloqueado

Los registros hasta las 15:43:22 siguen mostrando notebook controller is DISPOSED
y Cannot call start again. No se encontró un mensaje de cuota de tiempo o unidades
de cómputo agotadas. El error anterior de asignación menciona específicamente el
máximo de sesiones simultáneas; esto no demuestra agotamiento de cuota de uso.

La instalación activa de Jupyter es 2025.9.1, la misma del reporte oficial #17094,
que reproduce el fallo después de retirar un servidor y seleccionar otro. El reporte
describe que el selector puede mostrar el servidor nuevo mientras el documento
mantiene el controlador anterior. Su solución temporal es volver a cargar el archivo.
La corrección #17097 fue integrada el 20 de diciembre de 2025; no se ha verificado
qué versión publicada instalada por el usuario contiene todas las correcciones.

Con la T4 ya asignada, conservar ese servidor. Guardar y cerrar la pestaña del
notebook, volver a abrir el archivo y seleccionar la T4 existente. Probar print(1+1).
Si persiste, recargar la ventana y actualizar la extensión Jupyter de Microsoft
desde el administrador de extensiones de VS Code. No crear servidores adicionales
durante esta recuperación. La cuenta y el saldo de cómputo no son accesibles desde
las herramientas de esta conversación.

Referencias del fallo específico:
- https://github.com/microsoft/vscode-jupyter/issues/17094
- https://github.com/microsoft/vscode-jupyter/pull/17097

Se revisaron los logs locales de VS Code de la sesión 20261116T101335.

## Evidencia

- 15:26:57, extension host: TooManyAssignmentsError al solicitar un servidor
  prod-colab-gpu-t4-s; la respuesta dice que se superó el máximo de asignaciones
  simultáneas. No se ha determinado cuántas sesiones permite esta cuenta.
- Desde 15:28:14: NotebookController execute cells FAILED Cannot call start again.
- Desde 15:33:39: Jupyter registra notebook controller is DISPOSED.
- A las 15:35:06 vuelve a aparecer Cannot call start again.
- La extensión Colab también registra errores de conexión, recursos no disponibles
  y tiempos de espera en la misma sesión. No se ha demostrado una causa de red única.

Los errores de controlador explican que pulsar Ejecutar no llegue a ejecutar Python.
La última salida del notebook todavía indicaba GPU disponible False; no existe una
salida nueva del diagnóstico GPU que confirme el estado del kernel actual.

## Recuperación

1. Guardar el notebook con Ctrl+S.
2. Ctrl+Shift+P > Developer: Reload Window (Desarrollador: Recargar ventana).
3. Revisar los servidores Colab asignados. Si hay un servidor GPU válido, seleccionar
   su kernel para este notebook. Si se necesita crear uno nuevo, liberar únicamente
   las sesiones identificadas que ya no se usan. La guía de Colab documenta el
   comando Colab: Remove Server para retirar servidores asignados.
4. Elegir kernel > Colab > New Colab Server > una GPU disponible, si hace falta.
5. Probar una celda mínima: print('CONEXION RECUPERADA').
6. Ejecutar DIAGNÓSTICO GPU; solo con CUDA operativa continuar al entrenamiento.

Cerrar un servidor puede perder los archivos temporales y la memoria de esa sesión.
Los archivos persistentes de Drive y el notebook local se conservan. Al pasar a un
runtime nuevo, reconstruir la muestra y los tokens usando el plan guardado.
No se terminaron procesos ni servidores desde esta conversación.

Referencias:
- https://github.com/googlecolab/colab-vscode/wiki/User-Guide
- https://github.com/microsoft/vscode-jupyter/issues/16998
