#!/usr/bin/env python3
"""
Script para ejecutar todas las pruebas unitarias del proyecto

Este script ejecuta todas las pruebas unitarias de los módulos del traductor de señas
y genera un informe detallado de los resultados.

Autor: Equipo de desarrollo del traductor de señas
Versión: 2.0
Fecha: Septiembre 2023
"""

import unittest
import sys
import os
import time
import argparse
from datetime import datetime

# Agregar el directorio raíz al path para importar los módulos
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Importar los módulos de pruebas
from test_hand_detector import TestHandDetector
from test_gesture_recognizer import (
    TestGestureRecognizer, 
    TestBasicGestureRecognizer, 
    TestNumberGestureRecognizer, 
    TestAlphabetGestureRecognizer, 
    TestGestureRecognitionManager
)
from test_helpers import TestVideoUtils, TestImageUtils, TestLoggingUtils
from test_flask_app import TestFlaskApp, TestFlaskAppFunctions
from test_app_modular import TestAppModular, TestAppModularFunctions
from test_front import TestFrontApp
from test_settings import TestSettings


def create_test_suite():
    """
    Crea un conjunto de pruebas con todas las pruebas unitarias
    
    Returns:
        unittest.TestSuite: Conjunto de pruebas
    """
    # Crear un conjunto de pruebas
    suite = unittest.TestSuite()
    
    # Agregar pruebas de HandDetector
    suite.addTest(unittest.makeSuite(TestHandDetector))
    
    # Agregar pruebas de GestureRecognizer
    suite.addTest(unittest.makeSuite(TestGestureRecognizer))
    suite.addTest(unittest.makeSuite(TestBasicGestureRecognizer))
    suite.addTest(unittest.makeSuite(TestNumberGestureRecognizer))
    suite.addTest(unittest.makeSuite(TestAlphabetGestureRecognizer))
    suite.addTest(unittest.makeSuite(TestGestureRecognitionManager))
    
    # Agregar pruebas de Helpers
    suite.addTest(unittest.makeSuite(TestVideoUtils))
    suite.addTest(unittest.makeSuite(TestImageUtils))
    suite.addTest(unittest.makeSuite(TestLoggingUtils))
    
    # Agregar pruebas de FlaskApp
    suite.addTest(unittest.makeSuite(TestFlaskApp))
    suite.addTest(unittest.makeSuite(TestFlaskAppFunctions))
    
    # Agregar pruebas de AppModular
    suite.addTest(unittest.makeSuite(TestAppModular))
    suite.addTest(unittest.makeSuite(TestAppModularFunctions))
    
    # Agregar pruebas de Front
    suite.addTest(unittest.makeSuite(TestFrontApp))
    
    # Agregar pruebas de Settings
    suite.addTest(unittest.makeSuite(TestSettings))
    
    return suite


def run_tests(verbose=False, output_file=None):
    """
    Ejecuta todas las pruebas unitarias y genera un informe
    
    Args:
        verbose (bool): Si es True, muestra información detallada
        output_file (str): Ruta del archivo para guardar el informe
    
    Returns:
        bool: True si todas las pruebas pasaron, False en caso contrario
    """
    # Crear el conjunto de pruebas
    suite = create_test_suite()
    
    # Configurar el nivel de detalle
    if verbose:
        verbosity = 2
    else:
        verbosity = 1
    
    # Crear un runner de pruebas
    runner = unittest.TextTestRunner(verbosity=verbosity)
    
    # Ejecutar las pruebas y medir el tiempo
    start_time = time.time()
    result = runner.run(suite)
    end_time = time.time()
    
    # Calcular estadísticas
    total_tests = result.testsRun
    failures = len(result.failures)
    errors = len(result.errors)
    skipped = len(getattr(result, 'skipped', []))
    success_rate = ((total_tests - failures - errors) / total_tests) * 100 if total_tests > 0 else 0
    execution_time = end_time - start_time
    
    # Generar informe
    report = generate_report(result, total_tests, failures, errors, skipped, success_rate, execution_time)
    
    # Mostrar el informe en la consola
    print("\n" + "="*80)
    print("INFORME DE PRUEBAS UNITARIAS")
    print("="*80)
    print(report)
    print("="*80)
    
    # Guardar el informe en un archivo si se especificó
    if output_file:
        try:
            with open(output_file, 'w') as f:
                f.write("="*80 + "\n")
                f.write("INFORME DE PRUEBAS UNITARIAS\n")
                f.write("="*80 + "\n")
                f.write(report)
                f.write("="*80 + "\n")
            print(f"Informe guardado en: {output_file}")
        except Exception as e:
            print(f"Error al guardar el informe: {e}")
    
    # Devolver True si todas las pruebas pasaron
    return failures == 0 and errors == 0


def generate_report(result, total_tests, failures, errors, skipped, success_rate, execution_time):
    """
    Genera un informe detallado de los resultados de las pruebas
    
    Args:
        result: Resultado de las pruebas
        total_tests (int): Número total de pruebas
        failures (int): Número de pruebas fallidas
        errors (int): Número de pruebas con errores
        skipped (int): Número de pruebas omitidas
        success_rate (float): Porcentaje de éxito
        execution_time (float): Tiempo de ejecución en segundos
    
    Returns:
        str: Informe detallado
    """
    # Fecha y hora actual
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Cabecera del informe
    report = f"Fecha y hora: {now}\n"
    report += f"Tiempo de ejecución: {execution_time:.2f} segundos\n\n"
    
    # Resumen
    report += "RESUMEN:\n"
    report += f"Total de pruebas: {total_tests}\n"
    report += f"Pruebas exitosas: {total_tests - failures - errors}\n"
    report += f"Pruebas fallidas: {failures}\n"
    report += f"Pruebas con errores: {errors}\n"
    report += f"Pruebas omitidas: {skipped}\n"
    report += f"Tasa de éxito: {success_rate:.2f}%\n\n"
    
    # Detalles de pruebas fallidas
    if failures > 0:
        report += "PRUEBAS FALLIDAS:\n"
        for test, traceback in result.failures:
            report += f"- {test}: {traceback}\n"
        report += "\n"
    
    # Detalles de pruebas con errores
    if errors > 0:
        report += "PRUEBAS CON ERRORES:\n"
        for test, traceback in result.errors:
            report += f"- {test}: {traceback}\n"
        report += "\n"
    
    # Detalles de pruebas omitidas
    if skipped > 0:
        report += "PRUEBAS OMITIDAS:\n"
        for test, reason in getattr(result, 'skipped', []):
            report += f"- {test}: {reason}\n"
        report += "\n"
    
    # Conclusión
    if failures == 0 and errors == 0:
        report += "CONCLUSIÓN: Todas las pruebas pasaron exitosamente.\n"
    else:
        report += "CONCLUSIÓN: Algunas pruebas fallaron o tuvieron errores.\n"
    
    return report


def main():
    """
    Función principal para ejecutar las pruebas desde la línea de comandos
    """
    # Configurar el parser de argumentos
    parser = argparse.ArgumentParser(description='Ejecutar pruebas unitarias del traductor de señas')
    parser.add_argument('-v', '--verbose', action='store_true', help='Mostrar información detallada')
    parser.add_argument('-o', '--output', help='Archivo para guardar el informe')
    
    # Parsear los argumentos
    args = parser.parse_args()
    
    # Ejecutar las pruebas
    success = run_tests(verbose=args.verbose, output_file=args.output)
    
    # Devolver el código de salida apropiado
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()